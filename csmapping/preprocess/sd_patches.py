"""Filter training SD polylines against drivable-area rasters."""

import cv2
import numpy as np

# The legacy preprocessing expands the configured 100 m / 256 px training
# window by a factor of two for quality filtering, keeping the SD grid at 64.
MAP_METRES = 200
HD_PIXELS = 512
SD_PIXELS = 64
SEGMENT_METRES = 0.5
MIN_ROAD_IOU = 0.1


def _resample(points):
    if len(points) < 2:
        return points
    sampled = [points[0]]
    for endpoint in points[1:]:
        direction = endpoint - sampled[-1]
        length = np.linalg.norm(direction)
        if length > SEGMENT_METRES:
            step = (direction / length) * SEGMENT_METRES
            for _ in range(int(length / SEGMENT_METRES)):
                sampled.append(sampled[-1] + step)
        sampled.append(endpoint)
    return np.asarray(sampled)


def _pixels(points, image_size):
    return (image_size / MAP_METRES) * (points + MAP_METRES / 2)


def _road_mask(sample, nusc_map):
    if nusc_map is not None:
        x, y = sample["translation"][:2]
        return nusc_map.get_map_mask(
            (x, y, MAP_METRES, MAP_METRES),
            sample["yaw"],
            ["drivable_area"],
            (HD_PIXELS, HD_PIXELS),
        )[0].astype(np.uint8, copy=False)
    if sample["city_name"].startswith(("singapore-", "boston-")):
        raise ValueError("nuScenes SD filtering requires the official drivable-area map")
    mask = np.zeros((HD_PIXELS, HD_PIXELS), dtype=np.uint8)
    for polygon in sample["hd_links"]["drivable_area"]:
        cv2.fillPoly(mask, [_pixels(np.asarray(polygon)[:, :2], HD_PIXELS).astype(np.int32)], 1)
    return mask


def _selected_segments(links, road_mask):
    # A square dilation vectorizes the legacy endpoint 5×5 road-neighborhood check.
    nearby_road = cv2.dilate(road_mask, np.ones((5, 5), dtype=np.uint8))
    for link in links:
        points = _resample(np.asarray(link["pts_ego"], dtype=np.float64)[:, :2])
        if len(points) < 2:
            continue
        segments = np.stack((points[:-1], points[1:]), axis=1)
        endpoints = _pixels(segments, HD_PIXELS)
        # These 0.5 m segments are shorter than the legacy 2 px interpolation
        # cutoff. Keep in-bounds endpoints, duplicating one when the other clips.
        inside = ((0 <= endpoints) & (endpoints < HD_PIXELS)).all(axis=-1)
        retain = inside.any(axis=1)
        endpoints = endpoints[retain].astype(np.int32)
        inside = inside[retain]
        first = np.where(inside[:, :1], endpoints[:, 0], endpoints[:, 1])
        last = np.where(inside[:, 1:], endpoints[:, 1], endpoints[:, 0])
        hits = nearby_road[first[:, 1], first[:, 0]] & nearby_road[last[:, 1], last[:, 0]]
        for segment in segments[retain][hits.astype(bool)]:
            yield {"pts_ego": segment, "type": link["type"]}


def filter_patch_sd(sample, *, nusc_map=None):
    """Return a patch with the historical SD link filter and overlap score.

    Pass a nuScenes map for nuScenes patches. AV2 uses the patch's drivable-area
    polygons. Filtering uses the expanded 200 m quality window. The input
    geometry and downstream 100 m training crop retain their own extents.
    """
    links = sample["sd_links"]
    if not links:
        return {**sample, "truncated_sd_links": [], "filtered_sd_links": [], "iou": 0.0}

    road_mask = _road_mask(sample, nusc_map)
    truncated = list(_selected_segments(links, road_mask))
    sd_image = np.zeros((SD_PIXELS, SD_PIXELS), dtype=np.uint8)
    if truncated:
        points = np.asarray([segment["pts_ego"] for segment in truncated])
        # SD/cumulative-grid first axis is x, unlike the drivable-area mask.
        lines = np.ascontiguousarray(_pixels(points, SD_PIXELS)[:, :, ::-1], dtype=np.int32)
        cv2.polylines(sd_image, list(lines), False, 1, thickness=1)
    sd_image = cv2.resize(sd_image, (HD_PIXELS, HD_PIXELS), interpolation=cv2.INTER_NEAREST)
    kernel = int(5 * HD_PIXELS / MAP_METRES)
    dilated = cv2.dilate(sd_image, np.ones((kernel, kernel), dtype=np.uint8))
    union = np.count_nonzero(dilated | road_mask.T)
    iou = float(np.count_nonzero(dilated & road_mask.T) / union) if union else 0.0
    return {
        **sample,
        "truncated_sd_links": truncated,
        "filtered_sd_links": truncated if iou >= MIN_ROAD_IOU else [],
        "iou": iou,
    }
