"""Export one nuScenes drive and its single-session map for the demo renderer.

Inputs are a canonical scene (MapTRv2 or MapTracker record) and the ``maps.pkl`` written by
``csmapping single-session`` for that scene. Everything is placed in the nuScenes world frame:
MapTRv2 records already are; MapTracker records use a scene-local frame, which is mapped onto the
MapTRv2 lidar-to-world keyframes of the same scene by one rigid 2-D transform (fitted and checked).

Writes ``scene-map.json`` (per-frame detections, accumulated semantic cells, final map, Full GT),
``sensors.json`` (CAM_FRONT, CAM_FRONT_LEFT, CAM_FRONT_RIGHT and LIDAR_TOP streams) and
``export-validation.json`` (pose, camera and LiDAR alignment checks).
"""

import argparse
import json
from pathlib import Path
import pickle

import numpy as np

from csmapping.demo.nuscenes import FRONT_CAMERAS, lidar_points, load_scene_sensors, save_scene_sensors
from csmapping.geometry.poses import se32se2
from csmapping.mapping.association import LaneMapping
from csmapping.mapping.configuration import mapping_config
from csmapping.mapping.labels import CLASSES, Label2Name
from csmapping.preprocess.nuscenes_maps import NuscMap
from csmapping.single_session.runner import GEOMETRY_MODES
from csmapping.storage import CanonicalDataset

MAX_KEYFRAME_RESIDUAL_M = 0.05


def json_write(path, obj):
    path.write_text(json.dumps(obj, default=lambda x: x.tolist(), separators=(",", ":")) + "\n")


def _rigid(source, target):
    cs, ct = source.mean(0), target.mean(0)
    u, _, vt = np.linalg.svd((source - cs).T @ (target - ct))
    rotation = vt.T @ np.diag([1, np.sign(np.linalg.det(vt.T @ u.T))]) @ u.T
    return rotation, ct - rotation @ cs


def _check_alignment(raw_root, scene, carrier):
    """MapTRv2 world poses equal nuScenes LIDAR_TOP keyframes; camera and LiDAR agree in time and view."""
    scene_times = np.asarray(scene["timestamps"], dtype=np.int64)
    camera_stream, lidar_stream = carrier["CAM_FRONT"], carrier["LIDAR_TOP"]
    key_lidar = {record["sample_timestamp"]: record for record in lidar_stream if record["is_key_frame"]}
    key_camera = {record["sample_token"]: record for record in camera_stream if record["is_key_frame"]}
    if scene["scene_token"] != carrier["scene_token"] or len(key_lidar) != len(scene_times):
        raise ValueError("Canonical scene and nuScenes keyframe IDs disagree")
    translations, rotations, camera_deltas, heading, projected = [], [], [], [], []
    for count, (timestamp, expected) in enumerate(zip(scene_times, scene["trajectory"], strict=True), start=1):
        lidar = key_lidar[timestamp]
        camera = key_camera[lidar["sample_token"]]
        transform = lidar["sensor_to_world"]
        translations.append(float(np.linalg.norm(transform[:3, 3] - expected[:3, 3])))
        rotations.append(float(np.max(np.abs(transform[:3, :3] - expected[:3, :3]))))
        camera_deltas.append(camera["timestamp"] - lidar["timestamp"])
        heading.append(float(camera["sensor_to_world"][:3, 2] @ camera["ego_to_world"][:3, 0]))
        if count in (1, len(scene_times) // 2, len(scene_times)):
            world, _ = lidar_points(raw_root, lidar)
            pose = camera["sensor_to_world"]
            xyz = (world - pose[:3, 3]) @ pose[:3, :3]
            uvw = xyz[xyz[:, 2] > 1] @ camera["intrinsics"].T
            uv = uvw[:, :2] / uvw[:, 2, None]
            projected.append(int(np.all((uv >= 0) & (uv < [camera["width"], camera["height"]]), axis=1).sum()))
    if max(translations) > 1e-6 or max(rotations) > 1e-6:
        raise ValueError("MapTRv2 lidar-to-world poses differ from nuScenes calibrated keyframes")
    if max(np.abs(camera_deltas)) > 80_000 or min(heading) < 0.9 or min(projected) < 100:
        raise ValueError("Camera timestamp, heading, or LiDAR projection failed the nuScenes alignment check")
    missing = [record["filename"] for channel in (*FRONT_CAMERAS, "LIDAR_TOP") for record in carrier[channel]
               if not (raw_root / record["filename"]).is_file()]
    if missing:
        raise ValueError(f"Scene sensor files are incomplete ({len(missing)} missing): {missing[:5]}")
    return {"max_lidar_world_translation_error_m": max(translations),
            "max_lidar_world_rotation_matrix_error": max(rotations),
            "camera_minus_lidar_us": [min(camera_deltas), max(camera_deltas)],
            "camera_forward_ego_forward_min_dot": min(heading), "lidar_points_in_front_image": projected,
            "camera_frames": {channel: len(carrier[channel]) for channel in FRONT_CAMERAS},
            "lidar_scans": len(lidar_stream)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--scene-id", required=True)
    parser.add_argument("--detector", choices=("maptrv2", "maptracker"), default="maptrv2")
    parser.add_argument("--maps", type=Path, required=True, help="maps.pkl of a single-session run on this scene")
    parser.add_argument("--geometry", choices=GEOMETRY_MODES, default="simple",
                        help="Association settings used for the displayed accumulated cells")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    store = CanonicalDataset(args.data_root)
    world_ref = store.read_scene("nuscenes", "maptrv2", args.scene_id)
    record = world_ref if args.detector == "maptrv2" else store.read_scene("nuscenes", args.detector, args.scene_id)
    world_poses = np.array([se32se2(p) for p in world_ref["trajectory"]])
    poses = np.array([se32se2(p) for p in record["trajectory"]])
    rotation, translation = _rigid(poses[:, :2, 3], world_poses[:, :2, 3])
    residual = np.linalg.norm(poses[:, :2, 3] @ rotation.T + translation - world_poses[:, :2, 3], axis=1)
    if residual.max() > MAX_KEYFRAME_RESIDUAL_M:
        raise ValueError(f"{args.detector} keyframes do not match the world keyframes ({residual.max():.3f} m)")

    def to_world(xy):
        return np.asarray(xy, dtype=float)[:, :2] @ rotation.T + translation

    carrier = load_scene_sensors(args.raw_root, [args.scene_id], channels=(*FRONT_CAMERAS, "LIDAR_TOP"))[args.scene_id]
    alignment = _check_alignment(args.raw_root, world_ref, carrier)

    import csmapping.mapping.association as association
    association.tqdm = lambda iterable, **kwargs: list(iterable)
    frontend = LaneMapping(mapping_config("nuscenes", args.detector, geometry=args.geometry), name=args.scene_id)
    accumulated, observations = [], []
    for frame, pose in zip(record["frames"], poses, strict=True):
        frontend.online_mapping(frame, pose)
        grid = frontend.sem_grid_map.to_worlds()
        accumulated.append({name: to_world(grid[name]) if len(grid.get(name, ())) else np.empty((0, 2))
                            for name in CLASSES})
        state = frontend.frames[-1]
        local = state["local_map"].transform(state["ego2world"])
        observations.append([{"cls_name": Label2Name[label], "geom": to_world(item.points), "type": "vectorized"}
                             for label, _, item in local.iter_elements()])

    with args.maps.open("rb") as stream:
        final = [{**row, "geom": to_world(row["geom"])} for row in pickle.load(stream)[args.scene_id]]
    extent = np.concatenate([row["geom"] for row in final] + [world_poses[:, :2, 3]])
    limits = np.stack([extent.min(0) - 4, extent.max(0) + 4])
    center = limits.mean(0)
    truth = NuscMap(args.raw_root, world_ref["map_location"]).hd_links(center, (limits[1] - limits[0])[::-1])
    full_gt = [{"cls_name": name, "geom": line + center, "type": "vectorized"} for name in CLASSES for line in truth[name]]

    save_scene_sensors(args.output_dir / "sensors.json", {args.scene_id: carrier})
    json_write(args.output_dir / "scene-map.json", {
        "scene_id": args.scene_id, "map_location": world_ref["map_location"], "raw_root": str(args.raw_root),
        "data_root": str(args.data_root), "dataset": "nuscenes", "detector": args.detector,
        "timestamps": world_ref["timestamps"], "limits": limits, "lidar_scans": [], "observations": observations,
        "accumulated": accumulated, "fits": {str(len(poses)): final}, "full_gt": full_gt})
    report = {"scene": args.scene_id, "detector": args.detector, "maps": str(args.maps),
              "record_to_world_rotation_deg": float(np.degrees(np.arctan2(rotation[1, 0], rotation[0, 0]))),
              "record_to_world_translation_m": translation.tolist(), "keyframe_residual_max_m": float(residual.max()),
              "final_elements": len(final), "full_gt_elements": len(full_gt), "sensor_alignment": alignment}
    (args.output_dir / "export-validation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
