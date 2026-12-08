"""Run vector association, fitting, and evaluation one scene at a time."""

import argparse
from collections import defaultdict
from collections.abc import Mapping, Sequence
import csv
import json
from pathlib import Path
import pickle
from tempfile import TemporaryDirectory

import numpy as np

from ..geometry.poses import se32se2
from ..mapping.configuration import mapping_config


GEOMETRY_MODES = ("paper", "simple")


class _SceneCollection(Mapping):
    def __init__(self, dataset_store, dataset, detector, split):
        self._store = dataset_store
        self._group = dataset, detector
        self._ids = frozenset(dataset_store.scene_ids(dataset, detector, split=split))

    def __len__(self):
        return len(self._ids)

    def __iter__(self):
        return iter(self._ids)

    def __contains__(self, scene_id):
        return scene_id in self._ids

    def __getitem__(self, scene_id):
        if scene_id not in self._ids:
            raise KeyError(scene_id)
        return self._store.read_scene(*self._group, scene_id)


def _fit_scene(scene, scene_id, config):
    from ..mapping.association import LaneMapping, fit_associated_map

    trajectory = [se32se2(ego) for ego in scene["trajectory"]]
    frame_count = len(trajectory)
    if frame_count == 0 or len(scene["frames"]) != frame_count:
        raise ValueError(f"Scene {scene_id} must have matching nonempty pose and prediction sequences")
    if "gt_frames" in scene and len(scene["gt_frames"]) != frame_count:
        raise ValueError(f"Scene {scene_id} must have one ground-truth frame per pose when ground truth is provided")
    frontend = LaneMapping(config, name=scene_id)
    for index, (frame, ego) in enumerate(zip(scene["frames"], trajectory, strict=True)):
        association = frontend.online_mapping(frame, ego, fitting=index == frame_count - 1)

    return trajectory, fit_associated_map(frontend), frontend, association


def _write_results(output_dir, maps, result):
    output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir, prefix=".single-session-") as staging:
        stage = Path(staging)
        with (stage / "maps.pkl").open("wb") as stream:
            pickle.dump(maps, stream, protocol=pickle.HIGHEST_PROTOCOL)
        with (stage / "maps.json").open("w") as stream:
            vectors = {scene_id: [{**element, "geom": element["geom"].tolist()} for element in elements]
                       for scene_id, elements in maps.items()}
            json.dump({"format": "csmapping-vector-map-v1", "dataset": result["dataset"],
                       "detector": result["detector"], "coordinate_frame": "dataset-world",
                       "units": "metres", "scenes": vectors}, stream, separators=(",", ":"), allow_nan=False)
            stream.write("\n")
        with (stage / "mean_stats.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["metric", "pred", "mapping"])
            for metric in result["mean_stats"]["pred"]:
                writer.writerow([metric, *(result["mean_stats"][name][metric] for name in ("pred", "mapping"))])
        with (stage / "scene_results.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["scene_id", "frames", "pred", "mapping"])
            for scene_id, row in result["scene_results"].items():
                writer.writerow([scene_id, row["frames"], row.get("pred"), row.get("mapping")])
        (stage / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
        for name in ("maps.pkl", "maps.json", "mean_stats.csv", "scene_results.csv", "metrics.json"):
            (stage / name).replace(output_dir / name)


def run(
    scenes: Mapping,
    *,
    dataset: str,
    detector: str,
    output_dir: str | Path,
    scene_ids: Sequence[str] | None = None,
    geometry: str = "paper",
):
    """Construct maps from selected scenes and export frame-weighted metrics."""
    from ._evaluation import evaluate_scene

    if geometry not in GEOMETRY_MODES:
        raise ValueError(f"Unknown single-session geometry mode: {geometry}")
    config = mapping_config(dataset, detector, geometry=geometry)
    paper_config = mapping_config(dataset, detector)
    ids = sorted(scenes) if scene_ids is None else list(scene_ids)
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("Select at least one scene and list each scene once")
    missing = sorted(set(ids).difference(scenes))
    if missing:
        raise ValueError(f"Unknown scene IDs: {', '.join(missing)}")
    totals = {name: defaultdict(list) for name in ("pred", "mapping")}
    maps = {}
    scene_results = {}
    for scene_id in ids:
        scene = scenes[scene_id]
        trajectory, vector_map, frontend, association = _fit_scene(scene, scene_id, config)
        if geometry == "simple":
            from ._generic import refine_generic_map
            from ._simple import refine_simple_map

            refined = refine_generic_map(vector_map, scene["frames"], trajectory, paper_config)
            vector_map = refine_simple_map(vector_map, refined, frontend, association, scene["frames"],
                                           trajectory, paper_config)
        maps[scene_id] = vector_map
        row = {"frames": len(trajectory)}
        if "gt_frames" in scene:
            for method, stats in evaluate_scene(scene, trajectory, vector_map, paper_config).items():
                row[method] = float(np.mean([np.mean(stats[f"{name}_iou"]) for name in config.dataset.cls_names]))
                for key, values in stats.items():
                    totals[method][key].extend(values)
        scene_results[scene_id] = row

    mean_stats = {method: {key: float(np.mean(values)) for key, values in stats.items()} for method, stats in totals.items()}
    for stats in mean_stats.values():
        if stats:
            stats["miou"] = float(np.mean([stats[f"{name}_iou"] for name in config.dataset.cls_names]))
    result = {"dataset": dataset, "detector": detector, "mean_stats": mean_stats, "scene_results": scene_results}
    _write_results(Path(output_dir), maps, result)
    return result


def run_dataset(
    dataset_store,
    *,
    dataset: str,
    detector: str,
    output_dir: str | Path,
    scene_ids: Sequence[str] | None = None,
    limit: int | None = None,
    shard_index: int = 0,
    shard_count: int = 1,
    split: str = "val",
    geometry: str = "paper",
):
    """Use canonical validation IDs and optionally run a disjoint slice."""
    if limit is not None and limit < 1:
        raise ValueError("Scene limit must be positive")
    if not 0 <= shard_index < shard_count:
        raise ValueError("Shard index must be between zero and shard count minus one")
    scenes = _SceneCollection(dataset_store, dataset, detector, None if split == "all" else split)
    selected = sorted(scenes) if scene_ids is None else list(scene_ids)
    selected = selected[:limit][shard_index::shard_count]
    return run(scenes, dataset=dataset, detector=detector, output_dir=output_dir, scene_ids=selected, geometry=geometry)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--dataset", choices=("nuscenes", "av2"), required=True)
    parser.add_argument("--detector", choices=("maptrv2", "maptracker"), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--scene-id", action="append", dest="scene_ids")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--geometry", choices=GEOMETRY_MODES, default="paper",
                        help="paper: the published method; simple: linked front end with generic, CDTW recovery, "
                             "fold merge and a 2 m length filter")
    parser.add_argument("--split", choices=("val", "all"), default="val", help="Scene membership (default: val)")
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    args = parser.parse_args(argv)

    from csmapping.storage import CanonicalDataset

    result = run_dataset(CanonicalDataset(args.data_root), **{key: value for key, value in vars(args).items() if key != "data_root"})
    print(json.dumps(result["mean_stats"], indent=2))
