"""Window coordinates shared by vector mapping and data preparation."""

from typing import Tuple

from shapely import affinity
from shapely.geometry import Polygon, box


def get_patch_coord(
    patch_box: Tuple[float, float, float, float], patch_angle: float = 0.0
) -> Polygon:
    """
    Convert patch_box to shapely Polygon coordinates.
    :param patch_box: Patch box defined as [x_center, y_center, height, width].
    :param patch_angle: Patch orientation in degrees.
    :return: Box Polygon for patch_box.
    """
    patch_x, patch_y, patch_h, patch_w = patch_box

    x_min = patch_x - patch_w / 2.0
    y_min = patch_y - patch_h / 2.0
    x_max = patch_x + patch_w / 2.0
    y_max = patch_y + patch_h / 2.0

    patch = box(x_min, y_min, x_max, y_max)
    patch = affinity.rotate(
        patch, patch_angle, origin=(patch_x, patch_y), use_radians=False
    )

    return patch


def patch_to_box(center, patch_size, yaw):
    patch_box = (center[0], center[1], patch_size[0], patch_size[1])
    box_patch = get_patch_coord(patch_box, yaw)
    return box_patch
