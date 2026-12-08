"""Crowdsourced evaluation with the paper's basis-weight latent optimization."""

import csv
import json
import os
from pathlib import Path

import numpy as np
import torch
from diffusers import DPMSolverMultistepInverseScheduler, DPMSolverMultistepScheduler
from tqdm import tqdm

from .datasets import CLASSES, RegionDataset
from .models import DIFFUSION_SCHEDULE, LATENT_SHAPE, LatentDenoiser, load_denoiser

NUM_BASIS = 256
INVERSION_STEPS = 5
DENOISE_STEPS = 3
OPTIMIZATION_LR = 0.01
PAPER_MAPS = ("initial_map", "inversion_map", "optimized_map", "supervised_map")


def _scores(prediction, ground_truth, mask=None):
    prediction = prediction > 0
    ground_truth = ground_truth > 0
    if mask is not None:
        prediction = prediction & mask
        ground_truth = ground_truth & mask
    correct = (prediction & ground_truth).sum(dim=(2, 3), dtype=torch.float32)
    predicted = prediction.sum(dim=(2, 3), dtype=torch.float32)
    expected = ground_truth.sum(dim=(2, 3), dtype=torch.float32)
    union = (prediction | ground_truth).sum(dim=(2, 3), dtype=torch.float32)
    precision = correct / (predicted + 1e-10)
    recall = correct / (expected + 1e-10)
    return {
        "iou": correct / (union + 1e-10) * 100,
        "precision": precision * 100,
        "recall": recall * 100,
        "f1": 2 * precision * recall / (precision + recall + 1e-10) * 100,
    }


def _observation_weights(target, observation):
    background = observation[:, 3]
    total = observation[:, -1]
    pure_background = observation[:, :3].sum(dim=1) == 0
    thresholds = torch.zeros(target.shape[0], 1, 1, device=target.device)
    for index in range(target.shape[0]):
        counts = background[index][pure_background[index]]
        thresholds[index] = torch.quantile(counts, 0.85) if counts.numel() else torch.quantile(total[index], 0.5)
    reliable_background = pure_background & ((background > thresholds) | (background > 30))
    region = (target >= 0.5) | reliable_background.unsqueeze(1).expand_as(target)
    observed_weight = torch.where(
        total > 0.5, torch.ones_like(total),
        0.5 * (1 - torch.cos(np.pi * total / 0.5)) * 0.9 + 0.1,
    ) * (total > 0)
    weights = (torch.ones_like(target) * region) * observed_weight.float().unsqueeze(1)
    return weights / (weights.sum(dim=(1, 2, 3), keepdim=True) + 1e-6)


def _basis_from_checkpoint(path: Path, device: torch.device, *, allow_generate: bool):
    dimension = int(np.prod(LATENT_SHAPE))
    if path.exists():
        basis = torch.load(path, map_location="cpu", weights_only=True)
    elif allow_generate:
        matrix = torch.randn(dimension, dimension, device=device, dtype=torch.float64)
        basis, _ = torch.linalg.qr(matrix)
        basis = (basis * torch.sqrt(torch.tensor(dimension, device=device))).cpu().float()
        torch.save(basis, path)
    else:
        raise FileNotFoundError(path)
    if basis.ndim != 2 or basis.shape[0] < NUM_BASIS or basis.shape[1] != dimension:
        raise ValueError(f"Invalid Gaussian basis in {path}: {tuple(basis.shape)}")
    return basis[:NUM_BASIS].reshape(NUM_BASIS, *LATENT_SHAPE).to(device)


class BasisOptimizer:
    def __init__(self, model: LatentDenoiser, basis: torch.Tensor, num_iterations: int):
        self.model = model
        self.basis = basis
        self.num_iterations = num_iterations
        schedule = {key: value for key, value in DIFFUSION_SCHEDULE.items() if key != "clip_sample"}
        self.inverter = DPMSolverMultistepInverseScheduler(timestep_spacing="trailing", **schedule)
        self.denoiser = DPMSolverMultistepScheduler(timestep_spacing="trailing", **schedule)
        self.inverter.set_timesteps(INVERSION_STEPS)
        self.denoiser.set_timesteps(DENOISE_STEPS)

    @torch.no_grad()
    def invert(self, initial_map, encoded_sd):
        latent = self.model.vae.vae_encode(initial_map.float())
        self.inverter.set_timesteps(INVERSION_STEPS)
        end = int((self.inverter.timesteps - self.denoiser.timesteps[0]).abs().argmin())
        for timestep in self.inverter.timesteps[:end + 1]:
            noise = self.model.predict_noise(latent, timestep, encoded_sd=encoded_sd)
            latent = self.inverter.step(noise, timestep, latent).prev_sample
        return latent

    def decode(self, latent, encoded_sd):
        self.denoiser.set_timesteps(DENOISE_STEPS)
        latent = self.denoiser.init_noise_sigma * latent
        for timestep in self.denoiser.timesteps:
            latent = self.denoiser.scale_model_input(latent, timestep)
            noise = self.model.predict_noise(latent, timestep, encoded_sd=encoded_sd)
            latent = self.denoiser.step(noise, timestep, latent).prev_sample
        return self.model.vae.vae_decode(latent)

    def optimize(self, batch, *, record_snapshot=None):
        encoded_sd = self.model.encode_condition(batch["sd_map"]) if "sd_map" in batch else None
        initial_latent = self.invert(batch["initial_map"], encoded_sd)
        batch_size = initial_latent.shape[0]
        basis = self.basis.unsqueeze(0).expand(batch_size, -1, -1, -1, -1)
        basis = torch.cat([initial_latent.unsqueeze(1), basis], dim=1)
        basis = basis.reshape(batch_size, NUM_BASIS + 1, -1)
        weights = torch.zeros(batch_size, NUM_BASIS + 1, device=initial_latent.device)
        weights[:, 0] = 1
        weights.requires_grad_(True)
        initial_radius = (weights.detach().pow(2).sum(dim=1, keepdim=True) + 1e-9).sqrt()
        optimizer = torch.optim.Adam([weights], lr=OPTIMIZATION_LR)
        target = batch["target_map"]
        pixel_weights = _observation_weights(target, batch["obs_map"])
        target_foreground = target >= 0.5
        curve_visible = []
        curve_full = []

        for completed_steps in range(self.num_iterations):
            optimizer.zero_grad()
            latent = torch.matmul(weights.unsqueeze(1), basis).reshape(batch_size, *LATENT_SHAPE)
            prediction = self.decode(latent, encoded_sd)
            keep = (target_foreground & (prediction <= 1.0)) | (~target_foreground & (prediction >= 0.0))
            loss_weight = pixel_weights * keep.float()
            # Weights are disjoint across regions. Summing keeps each region's
            # gradient and Adam epsilon at the same scale as batch size one.
            loss = (((prediction - target) ** 2) * loss_weight).sum()
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                weights.div_((weights.pow(2).sum(dim=1, keepdim=True) + 1e-9).sqrt())
                weights.mul_(initial_radius)
                binary = prediction > 0.5
                if record_snapshot is not None:
                    record_snapshot(completed_steps, prediction)
                curve_visible.append(_scores(binary, batch["gt_map"], batch["mask_map"])["iou"])
                curve_full.append(_scores(binary, batch["gt_map"])["iou"])

        with torch.no_grad():
            final_latent = torch.matmul(weights.unsqueeze(1), basis).reshape(batch_size, *LATENT_SHAPE)
            inversion_map = self.decode(initial_latent, encoded_sd)
            optimized_map = self.decode(final_latent, encoded_sd)
            if record_snapshot is not None:
                record_snapshot(self.num_iterations, optimized_map)
        return (inversion_map, optimized_map, torch.stack(curve_visible).cpu().numpy(),
                torch.stack(curve_full).cpu().numpy().mean(axis=2))


def _mean_scores(region_scores):
    averaged = {}
    for area in ("visible", "full"):
        averaged[area] = {}
        for map_name in PAPER_MAPS:
            averaged[area][map_name] = {}
            for metric in ("iou", "precision", "recall", "f1"):
                average = np.mean(
                    [result[area][map_name][metric] for result in region_scores.values()], axis=0
                )
                averaged[area][map_name][metric] = {
                    **dict(zip(CLASSES, average.tolist())), "mean": float(np.mean(average))
                }
    return averaged


def evaluate(args):
    if args.vae_checkpoint is None:
        raise ValueError("Evaluation requires --vae-checkpoint")
    if (args.num_iterations < 1 or args.batch_size < 1 or not 0 < args.threshold < 1
            or args.total_shards < 1 or not 0 <= args.shard_id < args.total_shards):
        raise ValueError("Invalid iteration count, batch size, threshold or shard arguments")
    snapshot_steps = sorted(set(getattr(args, "snapshot_step", ())))
    if any(step < 0 or step > args.num_iterations for step in snapshot_steps):
        raise ValueError("--snapshot-step must be between 0 and --num-iterations")
    requested_snapshots = set(snapshot_steps)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.manual_seed(666)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("No CUDA device available; use --device cpu for a small diagnostic")

    use_sd = args.condition == "sd"
    raw_root = args.raw_nuscenes_root if use_sd else None
    dataset = RegionDataset(args.data_root, args.initializer_source, raw_root, use_sd=use_sd)
    all_ids = sorted(dataset.store.region_ids())
    ids = sorted(set(args.region_id)) if args.region_id is not None else all_ids
    if not set(ids) <= set(all_ids):
        raise ValueError(f"Unknown region IDs: {sorted(set(ids) - set(all_ids))}")
    parts = np.array_split(ids, args.total_shards)
    ids = parts[args.shard_id].tolist()
    if not ids:
        raise ValueError("No CSM regions selected")
    cached_sd_count = len(set(ids) & dataset.cached_sd_ids)
    if use_sd and cached_sd_count != len(ids) and raw_root is None:
        raise ValueError("SD condition rasters are incomplete. Prepare sd-conditions or supply --raw-nuscenes-root.")
    output = args.output_dir.resolve()
    region_directory = output / "regions"
    region_directory.mkdir(parents=True, exist_ok=True)
    basis_path = args.basis or output / "gaussian-basis.pt"
    basis = _basis_from_checkpoint(basis_path, device, allow_generate=args.basis is None)
    model = load_denoiser(args.vae_checkpoint, args.dit_checkpoint, args.condition)
    model = model.to(device).eval().requires_grad_(False)
    optimizer = BasisOptimizer(model, basis, args.num_iterations)

    by_region = {}
    with tqdm(total=len(ids), desc="CSM regions") as progress:
        for offset in range(0, len(ids), args.batch_size):
            selected = ids[offset:offset + args.batch_size]
            regions = [dataset.read(region_id) for region_id in selected]
            batch = {name: torch.cat([region[name] for region in regions]).to(device) for name in regions[0]}
            snapshots = {}

            def record_snapshot(step, prediction):
                if step in requested_snapshots:
                    snapshots[step] = (prediction > args.threshold).cpu().numpy()

            inversion, optimized, visible_curve, full_curve = optimizer.optimize(
                batch, record_snapshot=record_snapshot if snapshot_steps else None,
            )
            maps = dict(zip(PAPER_MAPS, (
                batch["initial_map"] > 0, inversion > args.threshold,
                optimized > args.threshold, batch["target_map"] > 0,
            )))
            scores = {}
            for area, mask in (("visible", batch["mask_map"]), ("full", None)):
                scores[area] = {
                    name: {metric: values.cpu().tolist()
                           for metric, values in _scores(image, batch["gt_map"], mask).items()}
                    for name, image in maps.items()
                }
            arrays = {name: image.cpu().numpy() for name, image in {
                **maps, "gt_map": batch["gt_map"], "mask_map": batch["mask_map"], "optimized_prob": optimized,
            }.items()}
            for index, region_id in enumerate(selected):
                by_region[region_id] = {
                    area: {name: {metric: values[index] for metric, values in metrics.items()}
                           for name, metrics in map_scores.items()}
                    for area, map_scores in scores.items()
                }
                curve = visible_curve[:, index]
                replay = {}
                if snapshot_steps:
                    replay = {
                        "iteration_steps": np.asarray(snapshot_steps, dtype=np.int32),
                        "iteration_maps": np.stack([snapshots[step][index] for step in snapshot_steps]),
                    }
                np.savez_compressed(
                    region_directory / f"{region_id}.npz",
                    **{name: values[index] for name, values in arrays.items()},
                    iou_curve_by_class=curve,
                    iou_curve=curve.mean(axis=1),
                    iou_curve_full=full_curve[:, index],
                    **replay,
                )
            progress.update(len(selected))
    summary = _mean_scores(by_region)
    output_description = {
        "condition": args.condition,
        "regions": ids,
        "data_root": str(args.data_root),
        "cached_sd_regions": cached_sd_count,
        "initializer_source": args.initializer_source,
        "vae_checkpoint": str(args.vae_checkpoint),
        "dit_checkpoint": str(args.dit_checkpoint),
        "basis": str(basis_path),
        "num_iterations": args.num_iterations,
        "batch_size": args.batch_size,
        "threshold": args.threshold,
        "curve_threshold": 0.5,
        "results_percent": summary,
    }
    if snapshot_steps:
        output_description["snapshot_steps"] = snapshot_steps
    (output / "metrics.json").write_text(json.dumps(output_description, indent=2) + "\n")
    with (output / "area-metrics.csv").open("w", newline="") as handle:
        rows = csv.writer(handle)
        rows.writerow(["region", "area", "map", "metric", *CLASSES])
        for region, areas in by_region.items():
            for area, maps in areas.items():
                for name, metrics in maps.items():
                    for metric, values in metrics.items():
                        rows.writerow([region, area, name, metric, *values])
    print(json.dumps({area: summary[area]["optimized_map"] for area in summary}, indent=2))
