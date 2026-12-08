"""Produce nuScenes HD/SD training patches and a spatially disjoint split."""

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import count, islice
from multiprocessing import get_context
import random

import numpy as np
from scipy.spatial import cKDTree

from .nuscenes_maps import NuscMap, ORIGINS, patch_box
from .sd_patches import filter_patch_sd


PATCH_SHAPE = (150, 150)


def simplify(points, threshold=0.01):
    if len(points) <= 2:
        return points
    start, end = points[0], points[-1]
    interior = points[1:-1]
    if np.allclose(start, end):
        distances = ((interior - start)**2).sum(axis=1)
    else:
        direction = (end - start) / np.linalg.norm(end - start)
        overflow = max((start-interior).dot(direction).max(), (interior-end).dot(direction).max(), 0)
        distances = overflow**2 + np.cross(interior-start, direction)**2
    index = int(distances.argmax()) + 1
    if distances[index-1] <= threshold**2:
        return points[[0, -1]]
    return np.concatenate((simplify(points[:index+1], threshold)[:-1], simplify(points[index:], threshold)))


def make_patch(maps, center, yaw, city):
    area = patch_box(center, PATCH_SHAPE, yaw)
    if maps.boundary.intersection(area).area < 0.75 * area.area:
        return None
    hd_links = maps.hd_links(center, PATCH_SHAPE, yaw, include_drivable=True)
    hd_links = {label: [simplify(line) for line in lines] for label, lines in hd_links.items()}
    sample = {"hd_links": hd_links, "sd_links": maps.sd_links(center, PATCH_SHAPE, yaw),
              "city_name": city, "translation": np.asarray(center), "yaw": yaw,
              "num_polylines": sum(map(len, hd_links.values())),
              "max_pts_per_polyline": max((len(p) for lines in hd_links.values() for p in lines), default=0)}
    return filter_patch_sd(sample, nusc_map=maps.map)


def sampled_poses(maps):
    index = 0
    for centerline in maps.map.discretize_centerlines(1.0):
        centerline = np.asarray(centerline)
        if len(centerline) < 2:
            continue
        directions = np.diff(centerline[:, :2], axis=0)
        yaw = np.degrees(np.arctan2(directions[:, 1], directions[:, 0]))
        for center, angle in zip(centerline[:, :2], np.append(yaw, yaw[-1])):
            yield f"{index:06d}", center, float(angle)
            index += 1


@lru_cache(maxsize=1)
def city_maps(raw_root, sd_root, city):
    return NuscMap(raw_root, city, sd_root)


def prepare_shard(job):
    from ..storage import CanonicalWriter

    root, identity, batch_size, raw_root, sd_root, city, shard, poses = job
    writer = CanonicalWriter(root, source_signature=identity, patch_batch_size=batch_size)
    if writer.reusable_patch_shard("nuscenes", city, shard):
        return city, shard, "cached"
    maps = city_maps(raw_root, sd_root, city)
    records = []
    for key, center, yaw in poses:
        record = make_patch(maps, center, yaw, city)
        if record is not None:
            records.append((key, record))
    writer.write_patch_shard("nuscenes", city, shard, records)
    return city, shard, len(records)


def prepare_patches(writer, raw_root, sd_root, *, cities=None, seed_dataset=None, patch_ids=None, workers=1):
    from ..storage import PATCH_SHARD

    def jobs():
        for city in cities or ORIGINS:
            if seed_dataset is None:
                poses = sampled_poses(city_maps(raw_root, None, city))
            else:
                keys = patch_ids or seed_dataset.patch_ids("nuscenes", city=city)
                seeds = ((key, seed_dataset.read_patch("nuscenes", key)) for key in keys if key.startswith(city + "/"))
                poses = ((key, seed["translation"], seed["yaw"]) for key, seed in seeds)
            for shard in count():
                block = list(islice(poses, PATCH_SHARD))
                if not block:
                    break
                yield writer.root, writer.source_signature, writer.patch_batch_size, raw_root, sd_root, city, shard, block

    if workers == 1:
        for city, shard, records_count in map(prepare_shard, jobs()):
            print(f"Patch shard {city}/{shard}: {records_count}", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
            for city, shard, records_count in pool.map(prepare_shard, jobs()):
                print(f"Patch shard {city}/{shard}: {records_count}", flush=True)


def split_patches(patches, regions, writer, *, exclusion=10, val_count=1000, seed=42):
    centers = defaultdict(list)
    for region_id in regions.region_ids():
        region = regions.read_region(region_id)
        centers[region["location"]].append(region["center"])
    trees = {city: cKDTree(points) for city, points in centers.items()}
    train, held_out = [], []
    for patch_id, position in patches.patch_positions("nuscenes"):
        city = patch_id.split("/", 1)[0]
        far_from_test = city not in trees or trees[city].query(position[:2])[0] > exclusion
        (train if far_from_test else held_out).append(patch_id)
    if len(held_out) < val_count:
        raise ValueError(f"Requested {val_count} validation patches, found {len(held_out)}")
    validation = random.Random(seed).sample(sorted(held_out), val_count)
    writer.write_patch_split("nuscenes", "train", sorted(train), exclusion_m=exclusion)
    writer.write_patch_split("nuscenes", "val", validation, exclusion_m=exclusion)
    print(f"Prepared {len(train)} train and {len(validation)} validation IDs", flush=True)
