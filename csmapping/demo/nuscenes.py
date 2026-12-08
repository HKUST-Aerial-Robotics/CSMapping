"""Read selected nuScenes sensor streams without loading the full devkit database."""

import json
from pathlib import Path

import ijson
import numpy as np
from scipy.spatial.transform import Rotation


CHANNELS = ("CAM_FRONT", "LIDAR_TOP")
FRONT_CAMERAS = ("CAM_FRONT_LEFT", "CAM_FRONT", "CAM_FRONT_RIGHT")
MATRICES = ("sensor_to_world", "ego_to_world", "sensor_to_ego", "intrinsics")


def _items(path):
    with path.open("rb") as handle:
        yield from ijson.items(handle, "item", use_float=True)


def pose_matrix(record):
    """Convert a nuScenes translation and scalar-first quaternion to a transform."""
    qw, qx, qy, qz = record["rotation"]
    matrix = np.eye(4)
    matrix[:3, :3] = Rotation.from_quat((qx, qy, qz, qw)).as_matrix()
    matrix[:3, 3] = record["translation"]
    return matrix


def load_scene_sensors(raw_root, scene_ids, *, sweeps=True, version="v1.0-trainval", channels=CHANNELS):
    """Return camera and LiDAR streams keyed by scene name, sorted by sensor time."""
    channels = tuple(dict.fromkeys(channels))
    db = Path(raw_root) / version
    scene_ids = set(scene_ids)
    scenes = {row["token"]: row for row in _items(db / "scene.json") if row["name"] in scene_ids}
    unknown = scene_ids - {row["name"] for row in scenes.values()}
    if unknown:
        raise ValueError(f"Scene missing from {version}: {sorted(unknown)}")
    carriers = {
        token: {"scene_token": token, "sample_timestamps": {}, **{channel: [] for channel in channels}}
        for token in scenes
    }
    scene_by_sample = {}
    for sample in _items(db / "sample.json"):
        if sample["scene_token"] in scenes:
            owner = carriers[sample["scene_token"]]
            owner["sample_timestamps"][sample["token"]] = sample["timestamp"]
            scene_by_sample[sample["token"]] = owner
    sensor_channel = {row["token"]: row["channel"] for row in _items(db / "sensor.json")}
    calibrations = {}
    for calibration in _items(db / "calibrated_sensor.json"):
        channel = sensor_channel[calibration["sensor_token"]]
        if channel in channels:
            intrinsics = calibration["camera_intrinsic"]
            calibrations[calibration["token"]] = (
                channel, pose_matrix(calibration), np.asarray(intrinsics) if intrinsics else None,
            )
    by_pose = {}
    for record in _items(db / "sample_data.json"):
        sample = record["sample_token"]
        calibration = calibrations.get(record["calibrated_sensor_token"])
        if sample not in scene_by_sample or calibration is None or (not sweeps and not record["is_key_frame"]):
            continue
        channel, calibrated, intrinsics = calibration
        owner = scene_by_sample[sample]
        record.update(sensor_to_ego=calibrated, intrinsics=intrinsics,
                      sample_timestamp=owner["sample_timestamps"][sample])
        owner[channel].append(record)
        by_pose.setdefault(record["ego_pose_token"], []).append(record)
    for row in _items(db / "ego_pose.json"):
        records = by_pose.pop(row["token"], ())
        if records:
            transform = pose_matrix(row)
            for record in records:
                if row["timestamp"] != record["timestamp"]:
                    raise ValueError(f"Sensor and ego pose timestamps differ for {record['token']}")
                record["ego_to_world"] = transform
                record["sensor_to_world"] = transform @ record["sensor_to_ego"]
        if not by_pose:
            break
    if by_pose:
        raise ValueError(f"Missing {len(by_pose)} ego poses in {version}")
    for carrier in carriers.values():
        for channel in channels:
            if not carrier[channel]:
                raise ValueError(f"No {channel} records for {carrier['scene_token']}")
            carrier[channel].sort(key=lambda item: item["timestamp"])
    return {row["name"]: carriers[token] for token, row in scenes.items()}


def save_scene_sensors(path, sensors):
    """Save only selected metadata for reuse across render passes."""
    Path(path).write_text(json.dumps(sensors, default=lambda value: value.tolist()) + "\n")


def read_scene_sensors(path):
    """Read a metadata selection serialized by save_scene_sensors."""
    sensors = json.loads(Path(path).read_text())
    for scene in sensors.values():
        for channel, stream in scene.items():
            if not (channel.startswith("CAM_") or channel.startswith("LIDAR_")):
                continue
            for record in stream:
                for name in MATRICES:
                    if record[name] is not None:
                        record[name] = np.asarray(record[name])
    return sensors


def nearest_record(stream, timestamps, timestamp):
    """Select the closest actual sensor timestamp, including either endpoint."""
    right = int(np.searchsorted(timestamps, timestamp))
    if right == 0:
        return stream[0]
    if right == len(stream) or timestamp - timestamps[right - 1] <= timestamps[right] - timestamp:
        return stream[right - 1]
    return stream[right]


def lidar_points(raw_root, record):
    """Read a nuScenes LiDAR sweep in the dataset's shared world frame."""
    points = np.fromfile(Path(raw_root) / record["filename"], dtype=np.float32).reshape(-1, 5)
    transform = record["sensor_to_world"]
    return points[:, :3] @ transform[:3, :3].T + transform[:3, 3], points[:, 3]
