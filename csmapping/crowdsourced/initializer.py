"""Regenerate the vector initializer from the MapTRv2 scenes of each CSM region."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from hashlib import file_digest, sha256
import json
import multiprocessing as mp
import os
from pathlib import Path

from csmapping.mapping.configuration import mapping_config


def initialize_region(dataset_store, region_id):
    source_ids = dataset_store.read_region(region_id)["scene_names"]
    return _fit_source_scenes(dataset_store, region_id, source_ids)


def _fit_source_scenes(dataset_store, region_id, source_ids):
    from csmapping.mapping.association import LaneMapping, fit_associated_map

    if not source_ids:
        raise ValueError(f"Region {region_id} has no source scenes")
    config = mapping_config("nuscenes", "maptrv2")
    config.fitting.ds_mtd = "max_num_35000"
    config.grid_mapping.bg_weight = {"ped_crossing": 0.1, "divider": 0.3, "boundary": 0.5}
    frontend = LaneMapping(config, name=region_id)
    for scene_index, scene_id in enumerate(source_ids):
        scene = dataset_store.read_scene("nuscenes", "maptrv2", scene_id)
        frames, poses = scene["frames"], scene["trajectory"]
        if not frames or len(frames) != len(poses):
            raise ValueError(f"Source scene {scene_id} has inconsistent frames and poses")
        final_scene = scene_index == len(source_ids) - 1
        for frame_index, (frame, pose) in enumerate(zip(frames, poses, strict=True)):
            # The original CSM frontend rasterizes with the original 4x4 poses.
            frontend.online_mapping(frame, pose, fitting=final_scene and frame_index == len(frames) - 1)
    return fit_associated_map(frontend)


def _digest(file):
    with file.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _cache_signature(dataset_store, region_id, source_ids, revision, verified_shards):
    collection = dataset_store.root / "scenes/nuscenes/maptrv2"
    index = dataset_store._index(collection)
    pieces = []
    for scene in source_ids:
        shard, row, _ = index[scene]
        if shard not in verified_shards:
            manifest = json.loads((shard / "manifest.json").read_text())
            digest = _digest(shard / "records.parquet")
            if manifest["files"]["records.parquet"] != digest:
                raise ValueError(f"Hash mismatch in input scene shard: {shard}")
            verified_shards[shard] = digest
        pieces.append((scene, row, verified_shards[shard]))
    contents = json.dumps([region_id, pieces, revision], separators=(",", ":"))
    return sha256(contents.encode()).hexdigest()


def _verify_output(path, ids, signature):
    if not path.exists():
        return False
    manifest = json.loads((path / "manifest.json").read_text())
    if manifest["ids"] != ids or manifest.get("source_signature") != signature:
        raise ValueError(f"Existing output has different region IDs or input signature: {path}")
    if manifest["rows"] != len(ids) or "records.parquet" not in manifest["files"]:
        raise ValueError(f"Incomplete initializer manifest: {path}")
    for name, digest in manifest["files"].items():
        if _digest(path / name) != digest:
            raise ValueError(f"Hash mismatch in completed initializer: {path / name}")
    return True


def _write_cached_region(job, *, data_root, cache_root):
    from csmapping.storage import CanonicalDataset, CanonicalWriter

    region_id, source_ids, signature = job
    root = cache_root / region_id
    path = root / "vector_initializers/vectors"
    if not _verify_output(path, [region_id], signature):
        vectors = _fit_source_scenes(CanonicalDataset(data_root), region_id, source_ids)
        CanonicalWriter(root, source_signature=signature).write_vector_initializers("vectors", [(region_id, vectors)])
    return region_id, CanonicalDataset(root).read_vector_initializer(region_id, source="vectors")


def _assign_gpu(queue):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(queue.get())


def write_initializers(dataset_store, writer, *, source, region_ids=None, gpus=None):
    from csmapping.storage import CanonicalWriter, _component

    source = _component(source)
    available = set(dataset_store.region_ids())
    selected = sorted(available) if region_ids is None else sorted(region_ids)
    if not selected or len(set(selected)) != len(selected):
        raise ValueError("Select at least one region and list each region once")
    missing = sorted(set(selected) - available)
    if missing:
        raise ValueError(f"Unknown CSM regions: {', '.join(missing)}")
    if gpus and (len(set(gpus)) != len(gpus) or min(gpus) < 0):
        raise ValueError("GPU IDs must be unique and nonnegative")

    package = Path(__file__).resolve().parents[1]
    sources = sorted((*package.joinpath("mapping").glob("*.py"), *package.joinpath("geometry").glob("*.py")))
    revision = [_digest(Path(__file__)), *(_digest(path) for path in sources)]
    jobs = []
    verified_shards = {}
    for region_id in selected:
        source_ids = dataset_store.read_region(region_id)["scene_names"]
        signature = _cache_signature(dataset_store, region_id, source_ids, revision, verified_shards)
        jobs.append((region_id, source_ids, signature))
    final_signature = sha256("".join(job[2] for job in jobs).encode()).hexdigest()
    destination = writer.root / "vector_initializers" / source
    if _verify_output(destination, selected, final_signature):
        return destination

    save_region = partial(_write_cached_region, data_root=dataset_store.root,
                          cache_root=writer.root / ".initializer-cache" / source)
    publisher = CanonicalWriter(writer.root, source_signature=final_signature)
    if gpus:
        context = mp.get_context("spawn")
        queue = context.Queue()
        for gpu in gpus:
            queue.put(gpu)
        with ProcessPoolExecutor(max_workers=len(gpus), mp_context=context,
                                 initializer=_assign_gpu, initargs=(queue,)) as executor:
            return publisher.write_vector_initializers(source, executor.map(save_region, jobs))
    return publisher.write_vector_initializers(source, map(save_region, jobs))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--source", default="recomputed")
    parser.add_argument("--region-id", action="append", dest="region_ids")
    parser.add_argument("--gpus", nargs="+", type=int, help="Use one independent worker per CUDA device ID")
    args = parser.parse_args(argv)

    from csmapping.storage import CanonicalDataset, CanonicalWriter

    result = write_initializers(CanonicalDataset(args.data_root), CanonicalWriter(args.output_root),
                                source=args.source, region_ids=args.region_ids, gpus=args.gpus)
    print(result)


if __name__ == "__main__":
    main()
