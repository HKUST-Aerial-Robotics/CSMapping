"""CPU-only rasterization of the nuScenes SD conditioning maps."""

import cv2
import numpy as np

MAP_WIDTH = 100
HD_PIXELS = 256
SD_PIXELS = 64


def raster_sd(polylines):
    image = np.zeros((SD_PIXELS, SD_PIXELS), dtype=np.uint8)
    for points in polylines:
        pixels = ((SD_PIXELS / MAP_WIDTH) * (points + 50.0)).astype(np.int32)
        for first, second in zip(pixels[:-1], pixels[1:]):
            cv2.line(image, tuple(first[::-1]), tuple(second[::-1]), color=1, thickness=1)
    return image[None].astype(np.float32)


def _resample_link(points):
    sampled = [points[0]]
    for point in points[1:]:
        segment = point - sampled[-1]
        length = np.linalg.norm(segment)
        if length > 0.5:
            step = (segment / length) * 0.5
            for _ in range(int(np.floor(length / 0.5))):
                sampled.append(sampled[-1] + step)
        sampled.append(point)
    return np.asarray(sampled)


def _segment_on_road(segment, road_mask):
    pixels = (HD_PIXELS / MAP_WIDTH) * (segment + 50.0)
    length = np.linalg.norm(pixels[-1] - pixels[0])
    if length >= 2:
        position = np.linspace(0, 1, int(length / 0.5))
        pixels = np.array([np.interp(position, (0, 1), pixels[:, axis]) for axis in range(2)]).T
    pixels = pixels[((0 <= pixels) & (pixels < HD_PIXELS)).all(axis=1)]
    if not len(pixels):
        return False
    for x, y in pixels[[0, -1]].astype(np.int32):
        x1, x2 = max(0, x - 2), min(HD_PIXELS, x + 3)
        y1, y2 = max(0, y - 2), min(HD_PIXELS, y + 3)
        if not road_mask[y1:y2, x1:x2].any():
            return False
    return True


class SDRasterizer:
    def __init__(self, root):
        self.root = root
        self.maps = {}

    def __call__(self, region):
        from nuscenes.map_expansion.map_api import NuScenesMap

        location = region["location"]
        if location not in self.maps:
            self.maps[location] = NuScenesMap(dataroot=str(self.root), map_name=location)
        center = region["center"]
        road_mask = self.maps[location].get_map_mask(
            (*center[:2], MAP_WIDTH, MAP_WIDTH), 0, ["drivable_area"], (HD_PIXELS, HD_PIXELS)
        )[0]
        segments = []
        for link in region["sd_links"]:
            points = _resample_link(np.asarray(link["pts_ego"], dtype=np.float64))
            for p0, p1 in zip(points[:-1], points[1:]):
                segment = np.array([p0, p1])
                if _segment_on_road(segment, road_mask):
                    segments.append(segment)
        return raster_sd(segments)
