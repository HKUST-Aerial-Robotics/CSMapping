"""Reduce MapTRv2 predictions to scene records without a trajectory side file."""

from collections import defaultdict
import json
from pathlib import Path
import pickle

import ijson
import numpy as np
from pyarrow.feather import read_table
from scipy.spatial.transform import Rotation


from ..geometry.poses import rt2se3
from ..mapping.labels import CLASSES


def items(path, prefix):
    with Path(path).open("rb") as source:
        yield from ijson.items(source, prefix, use_float=True)


def vector(points, label, confidence, *, flatten_xy=False):
    geom = np.asarray(points)
    if flatten_xy:
        geom = geom.reshape(-1, 2)
    return {"geom": geom, "cls_name": label,
            "type": "vectorized", "confidence": confidence}


def predictions(record, *, flatten_xy=False):
    return [vector(v["pts"], v["cls_name"], v["confidence_level"], flatten_xy=flatten_xy)
            for v in record["vectors"]]


def nuscenes_scenes(raw_root, prediction_path, annotation_path):
    """Convert detector JSON and trusted MapTRv2 infos to nuScenes scenes."""
    raw_root = Path(raw_root)
    scene_names = {}
    for version in ("v1.0-trainval", "v1.0-test"):
        with (raw_root / version / "scene.json").open() as source:
            scene_names.update((r["token"], r["name"]) for r in json.load(source))
    ground_truth = None
    if annotation_path is not None:
        with Path(annotation_path).open("rb") as source:
            infos = pickle.load(source)["infos"]
        ground_truth = {
            info["token"]: (info["scene_token"], [
                vector(marking, label, 1)
                for label, markings in info["annotation"].items() if label in CLASSES
                for marking in markings
            ]) for info in infos
        }
        del infos
    grouped = defaultdict(list)
    seen = set()
    for row in items(prediction_path, "results.item"):
        token = row["sample_token"]
        if token in seen:
            raise ValueError(f"Duplicate prediction for nuScenes sample {token}")
        seen.add(token)
        if ground_truth is None and "scene_token" not in row:
            raise ValueError(f"nuScenes sample {token} needs scene_token or matching annotations")
        scene_token, gt = (row["scene_token"], None) if ground_truth is None else ground_truth[token]
        if row.get("scene_token", scene_token) != scene_token:
            raise ValueError(f"Scene disagreement for nuScenes sample {token}")
        pose = rt2se3(row["lidar2global_rotation"], row["lidar2global_translation"])
        grouped[scene_token].append((row["timestamp"], pose, predictions(row, flatten_xy=True), gt, row["map_location"]))
    for scene_token, frames in grouped.items():
        times, poses, pred, gt, locations = zip(*sorted(frames, key=lambda row: row[0]))
        scene_name = scene_names[scene_token]
        record = {"scene_name": scene_name, "scene_token": scene_token, "map_location": locations[0],
                  "timestamps": list(times), "trajectory": list(poses), "frames": list(pred)}
        if ground_truth is not None:
            record["gt_frames"] = list(gt)
        yield scene_name, record


def read_av2_poses(log):
    columns = ("timestamp_ns", "qx", "qy", "qz", "qw", "tx_m", "ty_m", "tz_m")
    arrays = {name: values.to_numpy() for name, values in zip(columns, read_table(
        log / "city_SE3_egovehicle.feather", columns=list(columns)).columns)}
    rotations = Rotation.from_quat(np.column_stack([arrays[key] for key in columns[1:5]])).as_matrix()
    translations = np.column_stack([arrays[key] for key in columns[5:]])
    return {int(ts): rt2se3(rotation, translation) for ts, rotation, translation
            in zip(arrays["timestamp_ns"], rotations, translations)}


def av2_scenes(raw_root, prediction_path, annotation_path):
    """Convert MapTRv2 AV2 detections, annotations, and official poses."""
    split_root = Path(raw_root)
    ground_truth = None
    if annotation_path is not None:
        ground_truth = {
            row["sample_token"]: [vector(v["pts"], v["cls_name"], 1) for v in row["vectors"]]
            for row in items(annotation_path, "GTs.item")
        }
    grouped = defaultdict(list)
    seen = set()
    for row in items(prediction_path, "results.item"):
        token = row["sample_token"]
        if token in seen:
            raise ValueError(f"Duplicate prediction for AV2 sample {token}")
        seen.add(token)
        log_id, raw_timestamp = token.rsplit("_", 1)
        grouped[log_id].append((int(raw_timestamp), predictions(row), None if ground_truth is None else ground_truth[token]))
    for log_id, frames in grouped.items():
        log = split_root / log_id
        poses = read_av2_poses(log)
        map_file, = sorted((log / "map").glob("log_map_archive_*.json"))
        city = map_file.stem.split("____", 1)[1].split("_", 1)[0]
        times, pred, gt = zip(*sorted(frames, key=lambda row: row[0]))
        record = {"log_id": log_id, "location": city, "timestamp": list(times),
                  "trajectory": [poses[time] for time in times], "frames": list(pred)}
        if ground_truth is not None:
            record["gt_frames"] = list(gt)
        yield log_id, record
