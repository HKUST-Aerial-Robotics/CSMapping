"""Named preprocessing tasks used by the standalone command and plan runner."""

import argparse
import hashlib
import json
from pathlib import Path
import pickle


def writer_signature(inputs, *settings):
    from .plan import signature

    return hashlib.sha256(json.dumps([signature(inputs), *settings]).encode()).hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m csmapping prepare")
    tasks = parser.add_subparsers(dest="task", required=True)
    scenes = tasks.add_parser("maptr-scenes", help="write canonical scenes from detector predictions")
    scenes.add_argument("--data-root", type=Path, required=True)
    scenes.add_argument("--dataset", choices=("nuscenes", "av2"), required=True)
    scenes.add_argument("--raw-root", type=Path, required=True)
    scenes.add_argument("--predictions", type=Path, required=True)
    scenes.add_argument("--annotations", type=Path, help="Matching ground-truth export for scoring")
    scenes.add_argument("--validation-ids", type=Path)
    bundle = tasks.add_parser("tracker-scenes", help="store MapTracker's scene exports")
    bundle.add_argument("--data-root", type=Path, required=True)
    bundle.add_argument("--dataset", choices=("nuscenes", "av2"), required=True)
    tracker_inputs = bundle.add_mutually_exclusive_group(required=True)
    tracker_inputs.add_argument("--bundle", type=Path, help="Trusted aggregated MapTracker scene bundle")
    tracker_inputs.add_argument("--scene-dir", type=Path, help="Trusted per-scene MapTracker export directory")
    regions = tasks.add_parser("regions", help="select nuScenes regions and rebuild observations")
    regions.add_argument("--data-root", type=Path, required=True)
    regions.add_argument("--source-data", type=Path, help="canonical source for scene and optional region seed data")
    regions.add_argument("--raw-root", type=Path, required=True)
    regions.add_argument("--sd-root", type=Path, required=True)
    regions.add_argument("--region-id", action="append")
    regions.add_argument("--use-seed-regions", action="store_true")
    regions.add_argument("--retain-all-observations", action="store_true")
    regions.add_argument("--workers", type=int, default=1)
    regions.add_argument("--min-region-frames", type=int, default=250,
                         help="Density threshold for region selection (default: 250)")
    regions.add_argument("--min-region-sessions", type=int, default=6,
                         help="Minimum intersecting sessions (default: 6)")
    patches = tasks.add_parser("patches", help="extract nuScenes HD and SD training geometry")
    patches.add_argument("--data-root", type=Path, required=True)
    patches.add_argument("--raw-root", type=Path, required=True)
    patches.add_argument("--sd-root", type=Path, required=True)
    patches.add_argument("--source-data", type=Path, help="reuse exact existing patch poses for comparison")
    patches.add_argument("--city", action="append")
    patches.add_argument("--patch-id", action="append")
    patches.add_argument("--workers", type=int, default=1)
    patches.add_argument("--batch-size", type=int, default=8, help="records in an Arrow read batch")
    split = tasks.add_parser("splits", help="create a spatially disjoint nuScenes training split")
    split.add_argument("--data-root", type=Path, required=True)
    split.add_argument("--source-data", type=Path)
    split.add_argument("--region-source", type=Path)
    split.add_argument("--exclusion", type=int, default=10)
    split.add_argument("--val-count", type=int, default=1000)
    split.add_argument("--seed", type=int, default=42)
    initializer = tasks.add_parser("initializers", allow_abbrev=False, help="generate reusable crowdsourced vector initializers")
    initializer.add_argument("--data-root", type=Path, required=True)
    initializer.add_argument("--source-data", type=Path)
    conditions = tasks.add_parser("sd-conditions", help="cache SD evaluation conditions for offline use")
    conditions.add_argument("--data-root", type=Path, required=True)
    conditions.add_argument("--source-data", type=Path)
    conditions.add_argument("--raw-root", type=Path, required=True)
    plan = tasks.add_parser("pipeline", help="run a preparation plan and resume incomplete stages")
    plan.add_argument("--data-root", type=Path, required=True)
    plan.add_argument("--config", type=Path, required=True)
    plan.add_argument("--check", action="store_true", help="Check external inputs and stage dependencies without writing")
    verify = tasks.add_parser("verify", help="read back canonical shard checksums")
    verify.add_argument("--data-root", type=Path, required=True)

    args, remaining = parser.parse_known_args(argv)
    if args.task == "initializers":
        from ..crowdsourced.initializer import main as run_initializer
        return run_initializer(["--data-root", str(args.source_data or args.data_root),
                                "--output-root", str(args.data_root), *remaining])
    if remaining:
        parser.error(f"unrecognized arguments: {' '.join(remaining)}")
    if args.task == "sd-conditions":
        from ..crowdsourced.prepare_sd import main as prepare_sd

        return prepare_sd(["--data-root", str(args.data_root), "--raw-root", str(args.raw_root),
                           "--source-data", str(args.source_data or args.data_root)])
    if args.task == "pipeline":
        from .plan import run_plan
        return run_plan(args.config, args.data_root, main, check_only=args.check)
    from ..storage import CanonicalDataset, CanonicalWriter

    writer = CanonicalWriter(args.data_root)
    if args.task == "verify":
        print(json.dumps(CanonicalDataset(args.data_root).verify(), indent=2))
        return 0
    if args.task == "tracker-scenes":
        paths = sorted(args.scene_dir.glob("*.pkl")) if args.scene_dir else [args.bundle]
        if not paths:
            raise ValueError("No MapTracker scene exports found")
        writer = CanonicalWriter(args.data_root, source_signature=writer_signature(paths, "tracker-scenes"))
        if args.bundle:
            with args.bundle.open("rb") as stream:
                records = pickle.load(stream)
        else:
            records = {}
            for path in paths:
                with path.open("rb") as stream:
                    records[path.stem] = pickle.load(stream)
        for key, record in records.items():
            required = {"trajectory", "frames"}
            fields = required | (record.keys() & {"gt_frames"})
            if not required <= record.keys() or len({len(record[field]) for field in fields}) != 1:
                raise ValueError(f"Invalid MapTracker scene payload: {key}")
        writer.write_scenes(args.dataset, "maptracker", sorted(records.items()), split_by_id=dict.fromkeys(records, "val"))
        print(f"Prepared {len(records)} MapTracker scenes", flush=True)
        return 0
    if args.task == "regions":
        from .regions import prepare_regions

        source = CanonicalDataset(args.source_data or args.data_root)
        inputs = [source.root / "scenes/nuscenes/maptrv2", args.raw_root / "maps/expansion", args.sd_root]
        if args.use_seed_regions:
            inputs.append(source.root / "regions")
        settings = ["regions", args.use_seed_regions, args.retain_all_observations]
        if (args.min_region_frames, args.min_region_sessions) != (250, 6):
            settings.extend((args.min_region_frames, args.min_region_sessions))
        identity = writer_signature(inputs, *settings)
        writer = CanonicalWriter(args.data_root, source_signature=identity)
        return prepare_regions(source, writer, args.raw_root,
                               args.sd_root, region_ids=args.region_id, use_seed_regions=args.use_seed_regions,
                               retain_all=args.retain_all_observations, workers=args.workers,
                               min_frames=args.min_region_frames, min_sessions=args.min_region_sessions)
    if args.task == "patches":
        from .patches import prepare_patches
        if args.patch_id and not args.source_data:
            parser.error("--patch-id requires --source-data")
        source = CanonicalDataset(args.source_data) if args.source_data else None
        inputs = [args.raw_root / "maps/expansion", args.sd_root]
        if source:
            inputs.append(source.root / "patches/nuscenes")
        identity = writer_signature(inputs, "patches", args.city, args.patch_id, args.batch_size)
        writer = CanonicalWriter(args.data_root, source_signature=identity, patch_batch_size=args.batch_size)
        return prepare_patches(writer, args.raw_root, args.sd_root, cities=args.city,
                               seed_dataset=source, patch_ids=args.patch_id, workers=args.workers)
    if args.task == "splits":
        from .patches import split_patches
        source = CanonicalDataset(args.source_data or args.data_root)
        regions = CanonicalDataset(args.region_source) if args.region_source else source
        return split_patches(source, regions, writer, exclusion=args.exclusion, val_count=args.val_count, seed=args.seed)
    from .maptr import av2_scenes, nuscenes_scenes
    inputs = [args.predictions]
    if args.annotations is not None:
        inputs.append(args.annotations)
    if args.dataset == "nuscenes":
        inputs.extend(args.raw_root / name / "scene.json" for name in ("v1.0-trainval", "v1.0-test"))
        if args.validation_ids is None:
            from nuscenes.utils.splits import create_splits_scenes
            validation_ids = create_splits_scenes()["val"]
        else:
            validation_ids = args.validation_ids.read_text().split()
            inputs.append(args.validation_ids)
        splits = dict.fromkeys(validation_ids, "val")
        records = nuscenes_scenes(args.raw_root, args.predictions, args.annotations)
    else:
        inputs.extend(sorted(args.raw_root.glob("*/city_SE3_egovehicle.feather")))
        inputs.extend(sorted(args.raw_root.glob("*/map/log_map_archive_*.json")))
        records = list(av2_scenes(args.raw_root, args.predictions, args.annotations))
        splits = dict.fromkeys((scene_id for scene_id, _ in records), "val")
    writer = CanonicalWriter(args.data_root, source_signature=writer_signature(inputs, "maptr-scenes"))
    writer.write_scenes(args.dataset, "maptrv2", records, split_by_id=splits)
    print(f"Prepared {len(CanonicalDataset(args.data_root).scene_ids(args.dataset, 'maptrv2'))} MapTRv2 scenes", flush=True)
    return 0
