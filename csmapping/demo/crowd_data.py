"""Export observation, calibration and LiDAR data for a crowdsourced demo."""

import hashlib
import json
from pathlib import Path
import pickle

import h5py
import numpy as np
from scipy.spatial.distance import cdist

from csmapping.demo.nuscenes import lidar_points, load_scene_sensors, nearest_record, read_scene_sensors, save_scene_sensors
from csmapping.storage import CanonicalDataset


def content_digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def observed_foreground(observations):
    foreground = observations[:3].astype(np.float32)
    total = observations[-1:]
    normalized = foreground / (foreground + (total - foreground) * 0.5 + 1e-6)
    return (total > 0) & (normalized >= 0.5)


def export_cloud(raw_root, stream, center, *, voxel=0.43):
    # At 20 Hz the source sweeps are redundant for background geometry.
    points, strengths, times = [], [], []
    for record in stream[::8]:
        xyz, intensity = lidar_points(raw_root, record)
        loc = record["sensor_to_world"][:3, 3]
        valid = ((np.abs(xyz[:, :2] - center) < 68).all(axis=1) &
                 (xyz[:, 2] > -1.3) & (xyz[:, 2] < 14) &
                 (np.linalg.norm(xyz[:, :2] - loc[:2], axis=1) > 2.7))
        selection = xyz[valid]
        points.append(selection)
        strengths.append(intensity[valid])
        times.append(np.full(len(selection), record["timestamp"], np.int64))
    points = np.concatenate(points).astype(np.float32)
    strengths = np.concatenate(strengths)
    times = np.concatenate(times)
    _, chosen = np.unique(np.floor(points / voxel).astype(np.int32), axis=0, return_index=True)
    chosen.sort()
    return points[chosen], strengths[chosen], times[chosen]


def verify_opening(raw_root, name, geometry, sensors):
    raw_lidar = {record["timestamp"]: record for record in sensors["LIDAR_TOP"] if record["is_key_frame"]}
    camera = sensors["CAM_FRONT"]
    camera_times = [record["timestamp"] for record in camera]
    errors, delays, agreement = [], [], []
    for position, timestamp in zip(geometry["trajectory"], geometry["timestamps"], strict=True):
        lidar = raw_lidar[timestamp]
        image = nearest_record(camera, camera_times, timestamp)
        errors.append(float(np.max(np.abs(position - lidar["sensor_to_world"]))))
        delays.append(abs(image["timestamp"] - timestamp) / 1000)
        agreement.append(float(image["sensor_to_world"][:3, 2] @ image["ego_to_world"][:3, 0]))
    for channel in ("CAM_FRONT", "LIDAR_TOP"):
        for record in sensors[channel]:
            if not (raw_root / record["filename"]).is_file():
                raise FileNotFoundError(raw_root / record["filename"])
    if max(errors) > 1e-8 or max(delays) > 65 or min(agreement) < 0.95:
        raise ValueError(f"Calibration/pose mismatch for {name}: {max(errors)=}, {max(delays)=}, {min(agreement)=}")
    return {
        "canonical_lidar_keyframes": len(errors), "max_lidar_to_world_error": max(errors),
        "max_nearest_camera_to_lidar_delta_ms": max(delays), "min_camera_front_vs_ego_forward_cos": min(agreement),
        "available_cam_front_files": len(camera), "available_lidar_top_files": len(sensors["LIDAR_TOP"]),
    }


def archived_observation(folder, frame, name, local, pose, center, previous):
    path = folder / f"{frame:04d}.pkl"
    with path.open("rb") as stream:
        state = pickle.load(stream)
    counts = np.asarray(state["obs_image"])
    if (state["scene_name"] != name or state["local_id"] != local or state["global_frame_id"] != frame
            or not np.array_equal(center, state["center"])
            or not np.allclose(pose, state["ego2world"], rtol=0, atol=1e-8)
            or counts.shape != previous.shape or np.any(counts < previous)
            or np.any(counts > previous + 1) or not np.array_equal(counts, counts.astype(np.uint16))):
        raise ValueError(f"Unexpected archived observation {path}")
    return counts.astype(np.uint16)


def export(data_root, raw_root, region_id, opening, output, *, reference=None, sensor_cache=None,
           archive=None):
    """Use the region producer's exact rasterization with independent session accumulators."""
    from csmapping.preprocess.regions import AREA, IMAGE, compute_observations, project, scene_inputs

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    raw_root = Path(raw_root)
    dataset = CanonicalDataset(data_root)
    region = dataset.read_region(region_id)
    read_scene, _ = scene_inputs(dataset, indexed_layout=False)
    center = np.asarray(region["center"])
    canonical = [row["scene_name"] for row in region["sessions"]]
    if len(opening) != 2 or len(set(opening)) != 2 or not set(opening) <= set(canonical):
        raise ValueError("Opening must contain two distinct sessions in this region")
    order = list(opening) + [name for name in canonical if name not in opening]
    sensors = read_scene_sensors(sensor_cache) if sensor_cache else load_scene_sensors(raw_root, opening)
    sensors = {name: sensors[name] for name in opening}
    save_scene_sensors(output / "opening-sensors.json", sensors)
    checks, times, finals, native_finals = {}, {}, {}, {}
    frame = 0
    archived_counts = np.zeros((5, *IMAGE), dtype=np.uint16)
    file_path = output / "observations.h5"
    temporary = output / ".observations.h5"
    with h5py.File(temporary, "w") as stream:
        stream.create_dataset("center", data=center)
        for session in region["sessions"]:
            name = session["scene_name"]
            scene = read_scene(name)
            local = session["local_idx"]
            row = stream.create_group(name)
            row.create_dataset("local_ids", data=local)
            row.create_dataset("timestamps", data=np.asarray(scene["timestamps"])[local])
            row.create_dataset("poses", data=np.asarray(scene["trajectory"])[local])
            frames = row.create_dataset("cumulative", shape=(len(local), 5, *IMAGE), dtype=np.uint16,
                                        chunks=(1, 5, *IMAGE), compression="lzf", shuffle=True)
            archived_prefix = archived_counts
            for index, state in enumerate(compute_observations([session], read_scene, center, retain_all=True)):
                native_counts = state["obs_image"].astype(np.uint16)
                if archive:
                    archived_counts = archived_observation(archive, frame, name, local[index],
                                                           state["ego2world"], center, archived_counts)
                    prefix = archived_counts - archived_prefix
                    if not np.array_equal(native_counts[:3], prefix[:3]):
                        raise ValueError(f"Native semantic counts differ from archived region frame {frame}")
                    frames[index] = prefix
                else:
                    frames[index] = native_counts
                frame += 1
            native_finals[name] = native_counts
            finals[name] = frames[-1]
            times[name] = len(local)
            if name in opening:
                checks[name] = verify_opening(raw_root, name, scene, sensors[name])
                xyz, intensity, capture_time = export_cloud(raw_root, sensors[name]["LIDAR_TOP"], center)
                row.create_dataset("cloud", data=xyz, compression="lzf")
                row.create_dataset("cloud_intensity", data=intensity, compression="lzf")
                row.create_dataset("cloud_timestamps", data=capture_time, compression="lzf")
                checks[name]["selected_lidar_voxels"] = len(xyz)
        total = np.sum(list(finals.values()), axis=0, dtype=np.uint16)
        frozen_observations = dataset.read_observation(region_id)
        frozen_counts = frozen_observations["obs_image"]
        differences = np.abs(total.astype(np.float32) - frozen_counts)
        native_total = np.sum(list(native_finals.values()), axis=0, dtype=np.uint16)
        native_differences = np.abs(native_total.astype(np.float32) - frozen_counts)
        if (differences[:3].any() or (archive and differences.any())
                or not np.array_equal(total[-1:] > 0, frozen_counts[-1:] > 0)
                or not np.array_equal(observed_foreground(total), observed_foreground(frozen_counts))):
            raise ValueError("Aggregated foreground, coverage or supervision differs from the frozen observation")
        if reference:
            with np.load(reference) as frozen:
                exact = (np.array_equal(total[-1:] > 0, frozen["mask_map"]) and
                         np.array_equal(observed_foreground(total), frozen["supervised_map"]) and
                         np.array_equal(region["gt_image"], frozen["gt_map"]))
                if not exact:
                    raise ValueError("Coverage, supervision or GT differs from the frozen evaluation")
        stream.create_dataset("total", data=total, compression="lzf", shuffle=True)
        stream.create_dataset("gt_map", data=region["gt_image"], compression="lzf")
        first, second = (stream[name]["poses"][:, :2, 3] for name in opening)
    temporary.replace(file_path)
    cover_a, cover_b = (finals[name][-1] > 0 for name in opening)
    map_a, map_b = (observed_foreground(finals[name]).any(axis=0) for name in opening)
    closest = np.unravel_index(np.argmin(cdist(first, second)), (len(first), len(second)))
    midpoint = (first[closest[0]] + second[closest[1]]) / 2
    metadata = {
        "region": str(region_id), "location": region["location"], "center_xy_world_m": center.tolist(),
        "raster_layout": "semantic arrays indexed [class, world_x_cell, world_y_cell]",
        "raster_size": list(IMAGE), "area_m": list(AREA), "canonical_order": canonical,
        "playback_order": order, "opening_sessions": list(opening), "selected_keyframes_per_session": times,
        "observations_total": sum(times.values()), "calibration_checks": checks,
        "opening_world_alignment": {
            "closest_path_samples_world_distance_m": float(np.linalg.norm(first[closest[0]] - second[closest[1]])),
            "closest_path_midpoint_world_xy_m": midpoint.tolist(),
            "closest_path_midpoint_raster_indices_xy": project(midpoint[None], center)[0].tolist(),
            "first_only_covered_cells": int((cover_a & ~cover_b).sum()),
            "second_only_covered_cells": int((cover_b & ~cover_a).sum()),
            "shared_covered_cells": int((cover_a & cover_b).sum()),
            "shared_detected_semantic_cells": int((map_a & map_b).sum()),
        },
        "final_observation_exact": not bool(differences.any()),
        "final_observation_changed_cells_by_channel": np.count_nonzero(differences, axis=(1, 2)).tolist(),
        "final_observation_max_abs_count_error": float(differences.max()),
        "native_observation_changed_cells_by_channel": np.count_nonzero(native_differences, axis=(1, 2)).tolist(),
        "native_observation_max_abs_count_error": float(native_differences.max()),
        "archived_observations": str(archive) if archive else None,
        "foreground_counts_coverage_and_supervision_match": True,
        "frozen_reference_masks_exact": True if reference else None,
        "canonical_input": str(data_root), "nuScenes_raw_input": str(raw_root),
        "frozen_reference": str(reference) if reference else None,
        "frozen_reference_sha256": content_digest(reference) if reference else None,
    }
    (output / "observations.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata, indent=2), flush=True)
