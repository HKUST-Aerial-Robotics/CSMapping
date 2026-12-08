"""Run detector inference or build MapTracker scenes in the external detector environment."""

import argparse
from collections import defaultdict
import importlib
import os
from pathlib import Path
import pickle
import sys
from types import SimpleNamespace


CONFIGS = {
    ("maptrv2", "nuscenes"): "projects/configs/maptrv2/maptrv2_nusc_r50_24ep_all.py",
    ("maptrv2", "av2"): "projects/configs/maptrv2/maptrv2_av2_3d_r50_6ep.py",
    ("maptracker", "nuscenes"): (
        "plugin/configs/maptracker/nuscenes_oldsplit/maptracker_nusc_oldsplit_5frame_span10_stage3_joint_finetune.py"
    ),
    ("maptracker", "av2"): (
        "plugin/configs/maptracker/av2_oldsplit/maptracker_av2_oldsplit_5frame_span10_stage3_joint_finetune.py"
    ),
}


def prefix_rule(text):
    source, separator, target = text.partition("=")
    if not separator or not source or not target:
        raise argparse.ArgumentTypeError("Use OLD=NEW for a path-prefix rule")
    return source.rstrip("/"), str(Path(target).resolve())


def rebase(value, rules):
    if isinstance(value, str):
        for source, target in rules:
            if value == source or value.startswith(source + "/"):
                return target + value[len(source):]
        return value
    if isinstance(value, (list, tuple)):
        return type(value)(rebase(member, rules) for member in value)
    if isinstance(value, dict):
        return {name: rebase(member, rules) for name, member in value.items()}
    return value


def read_pickle(path):
    with open(path, "rb") as handle:
        return pickle.load(handle)


def write_pickle(path, value):
    with open(path, "wb") as handle:
        pickle.dump(value, handle, protocol=pickle.HIGHEST_PROTOCOL)


def annotation_config(args, cfg, matching=False):
    ann = args.annotations
    data = cfg.match_config.copy() if matching else cfg.data.test.copy()
    if "data_root" in data:
        data.data_root = str(args.raw_root)
    if args.rebase or (args.detector == "maptrv2" and args.dataset == "av2"):
        content = rebase(read_pickle(ann), args.rebase)
        if args.dataset == "av2" and args.detector == "maptrv2":
            from av2.map.map_api import ArgoverseStaticMap
            from tools.maptrv2.custom_av2_map_converter import get_boundary, get_divider, get_ped

            ids = sorted({row["log_id"] for row in content["samples"]})
            provided = content.get("id2map", {})
            maps = {}
            for log_id in ids:
                if isinstance(provided.get(log_id), dict):
                    maps[log_id] = provided[log_id]
                    continue
                matches = list((args.raw_root / log_id / "map").glob("log_map_archive_*.json"))
                if len(matches) != 1:
                    raise ValueError(f"Expected one official AV2 map file for {log_id} under {args.raw_root}")
                avm = ArgoverseStaticMap.from_json(matches[0])
                maps[log_id] = {
                    "boundary": get_boundary(avm), "divider": get_divider(avm), "ped_crossing": get_ped(avm),
                }
            content["id2map"] = maps
        normalized = args.output_dir / "resolved-infos"
        normalized.mkdir(exist_ok=True)
        normalized = normalized / ann.name
        write_pickle(normalized, content)
        if args.dataset == "av2" and args.detector == "maptracker":
            source = ann.with_name("maptrv2_val_samples_info.pkl")
            target = normalized.with_name(source.name)
            if not target.exists():
                target.symlink_to(source)
        ann = normalized
    data.ann_file = str(ann)
    if not matching:
        data.test_mode = True
        data.pop("samples_per_gpu", None)
    return data


def load_checkpoint(path):
    import numpy as np
    import torch

    numpy_types = [np.core.multiarray.scalar, np.dtype,
                   *(type(np.dtype(name)) for name in ("float32", "float64", "int64"))]
    with torch.serialization.safe_globals(numpy_types):
        return torch.load(path, weights_only=True, mmap=True, map_location="cpu")


def infer(args, cfg):
    from mmcv.parallel import MMDataParallel, collate
    from mmcv.runner import wrap_fp16_model
    from mmdet3d.datasets import build_dataset
    from mmdet3d.models import build_model
    import shutil
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("Detector inference requires a configured CUDA environment")
    data = annotation_config(args, cfg)
    is_maptr = args.detector == "maptrv2"
    if is_maptr:
        gt_name = "nuscenes_map_anns_all.json" if args.dataset == "nuscenes" else "av2_gt_map_anns_val.json"
        gt = args.output_dir / gt_name
        if args.map_gt is not None and gt != args.map_gt:
            shutil.copyfile(args.map_gt, gt)
        data.map_ann_file = str(gt)
    else:
        data.work_dir = str(args.output_dir)
        if args.limit_frames is not None:
            raise ValueError("Use --first-scene for a complete MapTracker smoke trajectory")
    dataset = build_dataset(data)
    cfg.model.pretrained = None
    if not is_maptr and "img_backbone" in cfg.model.backbone_cfg:
        # Strict loading supplies every backbone parameter from the detector checkpoint.
        cfg.model.backbone_cfg.img_backbone.pretrained = None
    cfg.model.train_cfg = None
    model = build_model(cfg.model, test_cfg=cfg.get("test_cfg"))
    checkpoint = load_checkpoint(args.checkpoint)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    if cfg.get("fp16") is not None:
        wrap_fp16_model(model)
    if is_maptr:
        model.CLASSES = checkpoint.get("meta", {}).get("CLASSES", dataset.CLASSES)
    model = MMDataParallel(model.cuda(), device_ids=[0]).eval()
    if args.first_scene:
        if is_maptr:
            raise ValueError("--first-scene applies to MapTracker")
        count = dataset.idx2scene[0][2]
    else:
        count = len(dataset) if args.limit_frames is None else min(args.limit_frames, len(dataset))

    from tqdm import trange
    results = []
    with torch.no_grad():
        for index in trange(count, desc="Detector inference"):
            item = dataset[index]
            if item is None:
                raise ValueError(f"No detector input for data index {index}")
            sample = collate([item], samples_per_gpu=1)
            results.extend(model(return_loss=False, rescale=True, **sample))
    if len(results) != count:
        raise ValueError(f"Expected {count} detector results, received {len(results)}")
    if is_maptr:
        # A prefix smoke exports matching GT for the same input frames.
        dataset.data_infos = dataset.data_infos[:count]
        produced = Path(dataset._format_bbox([row["pts_bbox"] for row in results], str(args.output_dir)))
        if args.dataset == "av2":
            produced = produced.replace(args.output_dir / "av2map_results.json")
    else:
        produced = dataset.format_results(results, prefix=str(args.output_dir), save_semantic=True)
    print(produced, flush=True)


def tracker_scenes(args, cfg):
    from mmdet3d.datasets import build_dataset
    import numpy as np
    from tqdm import tqdm
    from tools.data_converter.format_pred_gt import vis_gt_data, vis_pred_data
    from tools.tracking.prepare_gt_tracks import form_gt_track_single

    dataset = build_dataset(annotation_config(args, cfg, matching=True))
    by_scene = defaultdict(list)
    for index, row in enumerate(dataset.samples):
        by_scene[row["scene_name"]].append(index)
    predictions = defaultdict(list)
    for row in read_pickle(args.predictions):
        predictions[row["scene_name"]].append(row)
    if not predictions:
        raise ValueError("MapTracker predictions are empty")
    prepared_gt = read_pickle(args.gt_tracks) if args.gt_tracks else None
    roi = np.asarray(cfg.roi_size, dtype=np.float32)
    origin = np.asarray(cfg.pc_range[:2], dtype=np.float32)
    settings = SimpleNamespace(
        simplify=args.simplify if args.simplify is not None else (0.02 if args.dataset == "nuscenes" else 0.2),
        dataset_name="nuScenes" if args.dataset == "nuscenes" else "argoverse2",
        line_opacity=0.75,
        visualize=False,
    )
    output = args.output_dir / "scenes"
    output.mkdir(exist_ok=True)
    for scene, rows in tqdm(predictions.items(), desc="MapTracker scenes"):
        indices = by_scene[scene]
        expected = [str(dataset.samples[index]["token"]) for index in indices]
        actual = [str(row["meta"]["token"]) for row in rows]
        if expected != actual:
            raise ValueError(f"Prediction and annotation tokens differ for {scene}")
        if prepared_gt is None:
            _, gt = form_gt_track_single(scene, by_scene, dataset, str(output), cfg, settings)
        else:
            gt = prepared_gt[scene]
            if list(gt["sample_ids"]) != indices:
                raise ValueError(f"GT tracks and dataset sample indices differ for {scene}")
        result = vis_gt_data(scene, settings, dataset, {scene: gt}, origin, roi)
        result.update(vis_pred_data(scene, rows, origin, roi, settings))
        write_pickle(output / f"{scene}.pkl", result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkout", type=Path, required=True)
    parser.add_argument("--dataset", required=True, choices=("nuscenes", "av2"))
    parser.add_argument("--raw-root", required=True, type=Path)
    parser.add_argument("--annotations", required=True, type=Path, help="Trusted native detector info pickle")
    parser.add_argument("--output-dir", required=True, type=Path, help="Fresh per-export directory")
    parser.add_argument("--rebase", action="append", type=prefix_rule, default=[], metavar="OLD=NEW")
    parser.add_argument("--config", type=Path, help="Override the pinned experiment config")
    sub = parser.add_subparsers(dest="command", required=True)
    inference = sub.add_parser("infer")
    inference.add_argument("--detector", choices=("maptrv2", "maptracker"), required=True)
    inference.add_argument("--checkpoint", type=Path, required=True)
    inference.add_argument("--map-gt", type=Path, help="Existing matching MapTRv2 GT JSON to avoid regenerating it")
    smoke = inference.add_mutually_exclusive_group()
    smoke.add_argument("--limit-frames", type=int)
    smoke.add_argument("--first-scene", action="store_true")
    scenes = sub.add_parser("tracker-scenes")
    scenes.add_argument("--predictions", type=Path, required=True, help="Trusted MapTracker pos_predictions.pkl")
    scenes.add_argument("--gt-tracks", type=Path, help="Trusted matching GT track pickle. Omit to regenerate.")
    scenes.add_argument("--simplify", type=float)
    scenes.set_defaults(detector="maptracker")
    args = parser.parse_args()
    if getattr(args, "limit_frames", None) is not None and args.limit_frames < 1:
        parser.error("--limit-frames must be positive")
    if getattr(args, "simplify", None) is not None and args.simplify < 0:
        parser.error("--simplify must be nonnegative")
    for name, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, name, value.resolve())
    args.output_dir.mkdir(parents=True, exist_ok=False)

    os.chdir(args.checkout)
    sys.path.insert(0, str(args.checkout))
    import matplotlib.style
    from mmcv import Config
    import numpy as np

    for name, alias in (("bool", bool), ("int", int), ("float", float)):
        if name not in np.__dict__:
            setattr(np, name, alias)
    if "seaborn-v0_8-whitegrid" in matplotlib.style.library:
        matplotlib.style.library.setdefault("seaborn-whitegrid", matplotlib.style.library["seaborn-v0_8-whitegrid"])
    cfg = Config.fromfile(str(args.config or CONFIGS[(args.detector, args.dataset)]))
    plugins = cfg.plugin_dir if isinstance(cfg.plugin_dir, list) else [cfg.plugin_dir]
    for plugin in plugins:
        importlib.import_module(plugin.rstrip("/").replace("/", "."))
    if args.command == "infer":
        infer(args, cfg)
    else:
        tracker_scenes(args, cfg)


if __name__ == "__main__":
    main()
