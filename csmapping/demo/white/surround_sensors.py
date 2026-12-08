"""Index additional nuScenes surround-camera frames for visible facade color."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import ijson

from csmapping.demo.nuscenes import pose_matrix

CHANNELS = ("CAM_FRONT_LEFT", "CAM_FRONT_RIGHT", "CAM_BACK_LEFT", "CAM_BACK_RIGHT")


def rows(path):
    with path.open("rb") as stream:
        yield from ijson.items(stream, "item", use_float=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--sensors", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source = json.loads(args.sensors.read_text())
    db = args.raw / "v1.0-trainval"
    by_sample = {t: name for name, stream in source.items() for t in stream["sample_timestamps"]}
    channels = {row["token"]: row["channel"] for row in rows(db / "sensor.json")}
    calibs = {row["token"]: (channels[row["sensor_token"]], row)
              for row in rows(db / "calibrated_sensor.json") if channels[row["sensor_token"]] in CHANNELS}
    by_pose = defaultdict(list)
    by_scene = {name: {channel: [] for channel in CHANNELS} for name in source}
    for row in rows(db / "sample_data.json"):
        token = row["sample_token"]
        calib = calibs.get(row["calibrated_sensor_token"])
        if token not in by_sample or calib is None or not row["is_key_frame"]:
            continue
        channel, calibration = calib
        value = {name: row[name] for name in ("token", "filename", "timestamp", "width", "height", "sample_token")}
        value["intrinsics"] = calibration["camera_intrinsic"]
        by_scene[by_sample[token]][channel].append(value)
        by_pose[row["ego_pose_token"]].append((value, pose_matrix(calibration)))
    print(f"Found {sum(len(v) for v in by_pose.values())} side camera sample_data records", flush=True)
    for row in rows(db / "ego_pose.json"):
        targets = by_pose.pop(row["token"], ())
        if targets:
            pose = pose_matrix(row)
            for value, calib in targets:
                if value["timestamp"] != row["timestamp"]:
                    raise ValueError(value["token"])
                value["sensor_to_world"] = (pose @ calib).tolist()
        if not by_pose:
            break
    if by_pose:
        raise ValueError(f"Missing {len(by_pose)} calibrated ego poses")
    output = {name: {**sensors, "PHOTO_CAMERAS": {**by_scene[name], "CAM_FRONT": sensors["CAM_FRONT"]}}
              for name, sensors in source.items()}
    args.output.write_text(json.dumps(output, separators=(",", ":")) + "\n")
    print({name: {key: len(value) for key, value in channel.items()} for name, channel in by_scene.items()}, flush=True)


if __name__ == "__main__":
    main()
