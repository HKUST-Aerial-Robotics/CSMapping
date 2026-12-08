"""Rebuild paper-region layout and cumulative observations from canonical scenes."""

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from multiprocessing import get_context
from functools import lru_cache

import cv2
import numpy as np
from scipy.spatial import cKDTree
from shapely.geometry import LineString

from ..geometry.poses import rotation_to_yaw
from ..geometry.raster import paint_occupied_polyline
from ..mapping.labels import CLASSES
from .nuscenes_maps import NuscMap, patch_box


AREA = (100, 100)
IMAGE = (256, 256)
EGO = (60, 30)


def select_regions(trajectories, min_frames=250, min_sessions=6):
    """Select regions using the paper's density ranking and spatial suppression."""
    import open3d as o3d

    region_id = 0
    for city, scenes in trajectories.items():
        points = np.concatenate(list(scenes.values()))
        cloud = o3d.geometry.PointCloud()
        cloud.points = o3d.utility.Vector3dVector(np.column_stack((points, np.ones(len(points)))))
        waypoints = np.asarray(cloud.voxel_down_sample(1.0).points)[:, :2]
        counts = cKDTree(points).query_ball_point(waypoints, np.nextafter(AREA[0], 0), return_length=True)
        ranked = np.argsort(-counts, kind="stable")
        candidates = waypoints[ranked[counts[ranked] >= min_frames]]
        if not len(candidates):
            continue
        tree = cKDTree(candidates)
        rejected = np.zeros(len(candidates), dtype=bool)
        lines = {name: LineString(track) for name, track in scenes.items()}
        for i, waypoint in enumerate(candidates):
            if rejected[i]:
                continue
            rejected[tree.query_ball_point(waypoint, np.nextafter(AREA[0] // 2, 0))] = True
            center = [int(v) for v in waypoint]
            area = patch_box(center, AREA)
            scene_names = sorted(name for name, line in lines.items() if area.intersects(line))
            if len(scene_names) >= min_sessions:
                yield f"{region_id:03d}", {"center": center, "location": city, "scene_names": scene_names}
                region_id += 1


def scene_inputs(dataset, *, indexed_layout=True):
    @lru_cache(maxsize=32)
    def scene(scene_id):
        return dataset.read_scene("nuscenes", "maptrv2", scene_id)

    grouped = defaultdict(dict)
    if indexed_layout:
        if hasattr(dataset, "scene_motion"):
            tracks = [(timestamp, city, key, np.asarray(poses)[:, :2, 3])
                      for key, timestamp, city, poses in dataset.scene_motion("nuscenes", "maptrv2")]
        else:
            tracks = []
            for scene_id in dataset.scene_ids("nuscenes", "maptrv2"):
                row = scene(scene_id)
                tracks.append((row["timestamps"][0], row["map_location"], scene_id,
                               np.asarray(row["trajectory"])[:, :2, 3]))
        for _, city, name, trajectory in sorted(tracks, key=lambda row: row[0]):
            grouped[city][name] = trajectory
    return scene, grouped


def project(points, center):
    return ((points + (np.asarray(AREA) / 2 - center)) * (np.asarray(IMAGE) / AREA)).astype(np.int32)


def line_mask(lines, center):
    mask = np.zeros(IMAGE, dtype=bool)
    for line in lines:
        paint_occupied_polyline(mask, project(line, center))
    return mask


def rectangle_mask(corners, center):
    pixels = project(corners, center)
    origin = pixels.min(axis=0)
    width, height = pixels.max(axis=0) - origin + 1
    local = np.zeros((height, width), dtype=np.uint8)
    cv2.fillPoly(local, [np.ascontiguousarray(pixels - origin)], 1)
    y, x = np.where(local)
    x, y = x + origin[0], y + origin[1]
    inside = (x >= 0) & (x < IMAGE[0]) & (y >= 0) & (y < IMAGE[1])
    mask = np.zeros(IMAGE, dtype=bool)
    mask[x[inside], y[inside]] = True
    return mask


def compute_observations(sessions, scene, center, *, retain_all):
    cumulative = np.zeros((5, *IMAGE), dtype=np.float32)
    frame_id = 0
    travelled = []
    final = None
    for session in sessions:
        name = session["scene_name"]
        row = scene(name)
        travelled.append(name)
        for local in session["local_idx"]:
            pose = row["trajectory"][local]
            frame = row["frames"][local]
            by_class = defaultdict(list)
            for line in frame:
                if line["confidence"] >= 0.5:
                    points = line["geom"][:, :2] @ pose[:2, :2].T + pose[:2, 3]
                    by_class[line["cls_name"]].append(points)
            foreground = np.stack([line_mask(by_class[label], center) for label in CLASSES])
            any_fg = foreground.any(axis=0)
            yaw = rotation_to_yaw(pose[:3, :3], degrees=True)
            corners = np.asarray(patch_box(pose[:2, 3], EGO, yaw).exterior.coords)
            footprint = rectangle_mask(corners, center)
            cumulative[:3] += foreground
            cumulative[3] += footprint & ~any_fg
            cumulative[4] += footprint | any_fg
            final = {"global_frame_id": frame_id, "scene_name": name, "local_id": local,
                     "travelled_scenes": list(travelled), "ego2world": pose,
                     "center": center.tolist(), "map_patch_size": list(AREA), "map_image_size": list(IMAGE),
                     "frame": [line for line in frame if line["confidence"] > 0.5]}
            if retain_all:
                yield {**final, "obs_image": cumulative.copy()}
            frame_id += 1
    if final is None:
        raise ValueError("Region has no selected frames")
    if not retain_all:
        yield {**final, "obs_image": cumulative}


def region_builder(source_root, writer_root, raw_root, sd_root, retain_all, source_signature=None):
    from ..storage import CanonicalDataset, CanonicalWriter

    scene, _ = scene_inputs(CanonicalDataset(source_root), indexed_layout=False)
    writer = CanonicalWriter(writer_root, source_signature=source_signature)

    @lru_cache(maxsize=4)
    def maps(city):
        return NuscMap(raw_root, city, sd_root)

    return partial(build_region, scene=scene, writer=writer, maps=maps, retain_all=retain_all)


def build_region(item, *, scene, writer, maps, retain_all):
    key, layout = item
    mode = "full" if retain_all else "final"
    if writer.reusable_region(key, mode):
        return key, 0
    center = np.asarray(layout["center"])
    city, names = layout["location"], layout["scene_names"]
    sessions, region_tracks, tokens = [], [], []
    for name in names:
        row = scene(name)
        tokens.append(row["scene_token"])
        track = np.asarray(row["trajectory"])[:, :2, 3]
        chosen = np.flatnonzero((np.abs(track - center) < np.asarray(AREA) / 2).all(axis=1))
        if len(chosen):
            sessions.append({"scene_name": name, "local_idx": chosen.tolist()})
            region_tracks.append(track[chosen])
    hd = maps(city).hd_links(center, AREA)
    gt = np.stack([line_mask(hd[label], np.zeros(2)) for label in CLASSES]).astype(np.uint8)
    record = {"center": center.tolist(), "location": city, "scene_names": names, "scene_tokens": tokens,
              "sessions": sessions, "trajectories": region_tracks, "map_patch_size": AREA,
              "map_image_size": IMAGE, "gt_image": gt, "sd_links": maps(city).sd_links(center, AREA)}
    frame_ids = list(range(sum(len(s["local_idx"]) for s in sessions)))
    writer.write_region(key, record)
    writer.write_observations(key, compute_observations(sessions, scene, center, retain_all=retain_all),
                              frame_ids=frame_ids if retain_all else frame_ids[-1:], mode=mode)
    return key, len(frame_ids)


def configure_worker(*args):
    global build_in_worker
    build_in_worker = region_builder(*args)


def run_worker(item):
    return build_in_worker(item)


def prepare_regions(dataset, writer, raw_root, sd_root, *, region_ids=None, use_seed_regions=False,
                    retain_all=False, workers=1, min_frames=250, min_sessions=6):
    if min_frames < 1 or min_sessions < 1:
        raise ValueError("Region frame and session thresholds must be positive")
    _, trajectories = scene_inputs(dataset, indexed_layout=not use_seed_regions)
    if use_seed_regions:
        layouts = ((key, dataset.read_region(key)) for key in dataset.region_ids())
    else:
        layouts = select_regions(trajectories, min_frames=min_frames, min_sessions=min_sessions)
    layouts = [(key, layout) for key, layout in layouts if not region_ids or key in region_ids]
    if not layouts or (region_ids and {key for key, _ in layouts} != set(region_ids)):
        raise ValueError("Requested regions could not be selected")
    build_args = (dataset.root, writer.root, raw_root, sd_root, retain_all, writer.source_signature)
    if workers == 1:
        for key, frames in map(region_builder(*build_args), layouts):
            print(f"Region {key}: {frames if frames else 'cached'}", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn"),
                                 initializer=configure_worker, initargs=build_args) as pool:
            for key, frames in pool.map(run_worker, layouts):
                print(f"Region {key}: {frames if frames else 'cached'}", flush=True)
