from hashlib import file_digest
import json
import os
from pathlib import Path

import lightning as L
import torch
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger
from lightning.pytorch.strategies import DDPStrategy
from torch.utils.data import DataLoader

from .datasets import PatchDataset
from .models import LEARNING_RATE, LatentDenoiser, MapVAE, load_vae, read_checkpoint

TRAINING_DEFAULTS = {
    "vae": (256, 50_000),
    "dit": (192, 200_000),
}


def _configure_model(args, steps):
    if args.stage == "dit":
        if args.vae_checkpoint is None:
            raise ValueError("DiT training requires --vae-checkpoint")
        if args.bootstrap_vae is not None:
            raise ValueError("--bootstrap-vae applies to VAE training")
        return LatentDenoiser(load_vae(args.vae_checkpoint), args.condition, steps)

    model = MapVAE(steps)
    if args.resume is not None:
        if args.vae_checkpoint is not None or args.bootstrap_vae is not None:
            raise ValueError("Resume VAE training without a second initialization checkpoint")
    elif args.vae_checkpoint is not None and args.bootstrap_vae is not None:
        raise ValueError("Choose one VAE initialization checkpoint")
    elif args.vae_checkpoint is not None:
        model.load_state_dict(load_vae(args.vae_checkpoint).state_dict(), strict=True)
    elif args.bootstrap_vae is not None:
        model.bootstrap_stable_diffusion(args.bootstrap_vae)
    return model


def _validate_resume(path: Path, args, model):
    checkpoint = read_checkpoint(path)
    if "optimizer_states" not in checkpoint or "global_step" not in checkpoint:
        raise ValueError(f"{path} does not contain optimizer and step state")
    metadata = checkpoint.get("hyper_parameters", {})
    recorded = metadata.get("condition")
    if recorded is not None and recorded != args.condition:
        raise ValueError(f"{path} was trained with condition={recorded}")
    if set(checkpoint["state_dict"]) != set(model.state_dict()):
        raise ValueError(f"{path} does not contain a compatible {args.stage} model")
    if args.stage == "dit":
        for key, value in model.vae.state_dict().items():
            if not torch.equal(value, checkpoint["state_dict"][f"vae.{key}"]):
                raise ValueError(f"{path} was trained with a different frozen VAE")


def train(args):
    default_batch, default_steps = TRAINING_DEFAULTS[args.stage]
    global_batch = default_batch if args.global_batch_size is None else args.global_batch_size
    steps = default_steps if args.max_steps is None else args.max_steps
    if args.gpus < 0 or args.num_workers < 0 or steps < 1 or global_batch < 1:
        raise ValueError("Steps and batch size must be positive and GPU/worker counts nonnegative")
    if args.gpus > torch.cuda.device_count():
        raise RuntimeError(f"Requested {args.gpus} GPUs but {torch.cuda.device_count()} are visible")

    devices = max(1, args.gpus)
    if global_batch % devices:
        raise ValueError(f"Global batch size {global_batch} must be divisible by {devices} devices")
    local_batch = global_batch // devices
    L.seed_everything(666, workers=True)
    torch.set_float32_matmul_precision("high")
    use_sd = args.stage == "dit" and args.condition == "sd"
    train_data = PatchDataset(args.data_root, "train", use_sd, args.limit_train_samples)
    val_data = PatchDataset(args.data_root, "val", use_sd, args.limit_val_samples)
    if len(train_data) < global_batch:
        raise ValueError(f"Training has {len(train_data)} patches for global batch size {global_batch}")
    train_loader = DataLoader(
        train_data, batch_size=local_batch, shuffle=True, drop_last=True,
        num_workers=args.num_workers, pin_memory=bool(args.gpus),
        persistent_workers=args.num_workers > 0,
    )
    val_loader = DataLoader(
        val_data, batch_size=local_batch, num_workers=args.num_workers,
        pin_memory=bool(args.gpus),
    )
    model = _configure_model(args, steps)
    if args.resume is not None:
        _validate_resume(args.resume, args, model)

    output = args.output_dir.resolve()
    if int(os.environ.get("LOCAL_RANK", "0")) == 0:
        output.mkdir(parents=True, exist_ok=True)
        split_root = args.data_root / "splits/nuscenes/exclude-10"
        split_hashes = {}
        for split in ("train", "val"):
            with (split_root / split / "records.parquet").open("rb") as stream:
                split_hashes[split] = file_digest(stream, "sha256").hexdigest()
        fields = {
            "stage": args.stage, "condition": args.condition,
            "data_root": str(args.data_root.resolve()),
            "vae_checkpoint": str(args.vae_checkpoint) if args.vae_checkpoint else None,
            "bootstrap_vae": str(args.bootstrap_vae) if args.bootstrap_vae else None,
            "resume": str(args.resume) if args.resume else None,
            "split_sha256": split_hashes,
            "global_batch_size": global_batch, "gpu_count": args.gpus,
            "per_device_batch": local_batch, "accumulate_grad_batches": 1,
            "max_steps": steps, "learning_rate": LEARNING_RATE,
            "precision": "bf16-mixed" if args.gpus else "32-true",
            "train_patches": len(train_data), "validation_patches": len(val_data),
        }
        (output / "training.json").write_text(json.dumps(fields, indent=2) + "\n")
        print(json.dumps(fields), flush=True)
    interval = 50_000 if args.condition == "none" else 20_000
    checkpoint = ModelCheckpoint(
        dirpath=output / "checkpoints", filename=f"{args.stage}-{{step:06d}}",
        every_n_train_steps=interval, save_last=True, save_top_k=-1,
    )
    strategy = (
        DDPStrategy(find_unused_parameters=args.stage == "vae")
        if devices > 1 else "auto"
    )
    trainer = L.Trainer(
        accelerator="gpu" if args.gpus else "cpu",
        devices=devices, num_nodes=1, strategy=strategy,
        precision="bf16-mixed" if args.gpus else "32-true",
        max_steps=steps, max_epochs=-1, accumulate_grad_batches=1,
        gradient_clip_val=0.1, gradient_clip_algorithm="norm",
        logger=CSVLogger(output, name="metrics"), callbacks=[checkpoint],
        num_sanity_val_steps=2, log_every_n_steps=2,
    )
    trainer.fit(model, train_loader, val_loader, ckpt_path=args.resume)
