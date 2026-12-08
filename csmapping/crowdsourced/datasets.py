"""Rasterize packed training patches and CSM observations on demand."""

import os
import random
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation
from torch.utils.data import Dataset

from ..geometry.raster import paint_occupied_polyline
from ..mapping.labels import CLASSES
from ..storage import CanonicalDataset

from .sd_raster import HD_PIXELS, MAP_WIDTH, SD_PIXELS, SDRasterizer, raster_sd

CLASS_CHANNEL = {category: channel for channel, category in enumerate(CLASSES)}


def _draw_hd_points(image, points):
    valid = ((0 <= points) & (points < HD_PIXELS)).all(axis=1)
    rows, cols = points[valid].T
    image[rows, cols] = 1


def raster_hd(links, rotation, translation):
    image = np.zeros((3, HD_PIXELS, HD_PIXELS), dtype=np.float32)
    for category, channel in CLASS_CHANNEL.items():
        for points in links.get(category, ()):
            xy = points[:, :2]
            xy = (xy @ rotation.T + translation).astype(xy.dtype, copy=False)
            px = ((xy - np.array([-50.0, -50.0])) * (HD_PIXELS / MAP_WIDTH)).astype(np.int32)
            paint_occupied_polyline(image[channel], px)
    return image


def raster_initializer(elements, center):
    image = np.zeros((3, HD_PIXELS, HD_PIXELS), dtype=np.float32)
    for element in elements:
        channel = CLASS_CHANNEL.get(element["cls_name"])
        if channel is None:
            continue
        xy = element["geom"][:, :2] - np.array([-50.0, -50.0]) - center
        points = (xy * (HD_PIXELS / MAP_WIDTH)).astype(np.int32)
        if element["type"] == "vectorized":
            paint_occupied_polyline(image[channel], points)
        elif element["type"] == "points":
            _draw_hd_points(image[channel], points)
        else:
            raise ValueError(f"Unknown initializer element type {element['type']}")
    return image


def _soft_rasterize(image):
    foreground = image == 1
    image[foreground] = 0.6 + 0.4 * (1 - np.random.rand(foreground.sum())) ** 0.5
    background = ~foreground
    image[background] = 1 - (0.6 + 0.4 * (1 - np.random.rand(background.sum())) ** 0.5)
    return image


class PatchDataset(Dataset):
    def __init__(self, root: Path, split: str, use_sd: bool, limit: int | None = None):
        self.root = root
        self.use_sd = use_sd
        self._store = None
        self._pid = None
        self.ids = list(CanonicalDataset(root).patch_ids("nuscenes", split=split))[:limit]
        if not self.ids:
            raise ValueError(f"No nuScenes patches for {split} in {root}")

    @property
    def store(self):
        pid = os.getpid()
        if self._pid != pid:
            self._store = CanonicalDataset(self.root)
            self._pid = pid
        return self._store

    def __getstate__(self):
        return {**vars(self), "_store": None, "_pid": None}

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        columns = ("hd_links", "filtered_sd_links") if self.use_sd else ("hd_links",)
        patch = self.store.read_patch("nuscenes", self.ids[index], columns=columns)
        angle = np.random.uniform(-180, 180)
        rotation = Rotation.from_euler("z", angle, degrees=True).as_matrix()[:2, :2]
        translation = np.random.uniform(-3, 3, size=2)
        hd_image = _soft_rasterize(raster_hd(patch["hd_links"], rotation, translation))
        sample = {"hd_bev_image": hd_image}
        if self.use_sd:
            links = patch["filtered_sd_links"]
            if random.random() <= 0.2 or not links:
                sample["sd_map"] = np.zeros((1, SD_PIXELS, SD_PIXELS), dtype=np.float32)
            else:
                points = (
                    np.asarray(link["pts_ego"], dtype=np.float64) @ rotation.T + translation
                    for link in links
                )
                sample["sd_map"] = raster_sd(points)
        return sample


class RegionDataset:
    def __init__(
        self, root: Path, initializer: str, raw_nuscenes_root: Path | None, *, use_sd: bool,
    ):
        self.store = CanonicalDataset(root)
        self.initializer = initializer
        self.use_sd = use_sd
        self.raw_sd = SDRasterizer(raw_nuscenes_root) if raw_nuscenes_root is not None else None
        self.cached_sd_ids = set(self.store.sd_condition_ids()) if use_sd else set()

    def read(self, region_id: str):
        region = self.store.read_region(region_id)
        vectors = self.store.read_vector_initializer(region_id, source=self.initializer)
        initial = raster_initializer(vectors, region["center"])
        observed = self.store.read_observation(region_id)["obs_image"]
        foreground = observed[:3].astype(np.float32)
        total = observed[-1:].astype(np.float32)
        normalized = foreground / (foreground + (total - foreground) * 0.5 + 1e-6)
        result = {
            "initial_map": initial,
            "target_map": ((total > 0) & (normalized >= 0.5)).astype(np.float32),
            "gt_map": np.asarray(region["gt_image"]),
            "mask_map": total > 0,
            "obs_map": observed,
        }
        if self.use_sd:
            if region_id in self.cached_sd_ids:
                result["sd_map"] = self.store.read_sd_condition(region_id).astype(np.float32)
            else:
                if self.raw_sd is None:
                    raise FileNotFoundError(f"SD condition missing for region {region_id}")
                result["sd_map"] = self.raw_sd(region)
        return {name: torch.as_tensor(value).unsqueeze(0) for name, value in result.items()}
