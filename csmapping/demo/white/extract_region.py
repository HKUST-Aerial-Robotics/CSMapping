"""Gather the actual Region 008 selected drives in shared nuScenes coordinates."""

from collections import defaultdict
import argparse
import json
from pathlib import Path

import numpy as np

from .static_lidar import lidar, object_tracks, remove_objects


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--sensors", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stride", type=int, default=3)
    args = parser.parse_args()
    sensors = json.loads(args.sensors.read_text())
    names = ("scene-0582", "scene-0769")
    center = np.array([1243.0, 985.0])
    lo, hi = center - 50, center + 50
    samples = {key: timestamp for name in names for key, timestamp in sensors[name]["sample_timestamps"].items()}
    tracks = object_tracks(args.raw, samples)
    xyz_chunks, intensity_chunks, scene_chunks = [], [], []
    receipts = defaultdict(list)
    for sequence, name in enumerate(names):
        for i, record in enumerate(sensors[name]["LIDAR_TOP"][::args.stride]):
            world, scan = lidar(args.raw, record)
            distance = np.linalg.norm(scan[:, :2], axis=1)
            keep = (distance > 2.3) & (distance < 49) & ((world[:, :2] >= lo) & (world[:, :2] < hi)).all(axis=1)
            keep &= (world[:, 2] > -1.15) & (world[:, 2] < 17)
            world, reflectance = world[keep], scan[keep, 3]
            static = remove_objects(world, record["timestamp"], tracks)
            points = world[static]
            xyz_chunks.append(points)
            intensity_chunks.append(reflectance[static])
            scene_chunks.append(np.full(len(points), sequence, dtype=np.uint8))
            receipts[name].append({"token": record["token"], "timestamp_us": record["timestamp"],
                                   "static_returns": len(points), "removed_dynamic_returns": int(np.sum(~static))})
            if i % 26 == 0:
                print(f"{name}: {i + 1} calibrated sweeps read", flush=True)
    np.savez(args.output / "region-008-static-returns.npz", xyz=np.concatenate(xyz_chunks),
             intensity=np.concatenate(intensity_chunks), session=np.concatenate(scene_chunks))
    counts = {name: {"scans": len(data), "static_returns": sum(row["static_returns"] for row in data),
                    "dynamic_returns_removed": sum(row["removed_dynamic_returns"] for row in data)}
              for name, data in receipts.items()}
    print(counts, flush=True)
    (args.output / "region-008-filters.json").write_text(json.dumps(
        {"region": "008", "world_bounds_xy": [lo.tolist(), hi.tolist()], "sensor_metadata": str(args.sensors),
         "tracked_dynamic_objects": len(tracks), "sources": counts, "scans": dict(receipts)}, indent=2) + "\n")


if __name__ == "__main__":
    main()
