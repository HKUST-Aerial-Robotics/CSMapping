"""Polyline rasterization used by association and evaluation.

Adapted from VectorMapMerge (80897e6).
"""

from typing import List, Tuple

import cv2
import numpy as np
import skimage.draw as skimage_draw
from skimage.draw import line, line_aa

def interpolate_z(x1, y1, z1, x2, y2, z2, x, y):
    precise = False
    if precise:
        # Direction vector
        dir_vector = np.array([x2 - x1, y2 - y1])
        point_vector = np.array([x - x1, y - y1])

        # Projection ratio
        t = np.dot(point_vector, dir_vector) / np.dot(dir_vector, dir_vector)

        # Compute z from ratio t
        z = z1 + t * (z2 - z1)
        return z
    else:
        # Deltas between the two points
        dx = x2 - x1
        dy = y2 - y1
        dz = z2 - z1

        # Avoid division by zero
        if dx == 0 and dy == 0:
            return (z1 + z2) / 2

        # Position ratio of (x, y) relative to (x1, y1)
        # Approximate by a distance ratio; assumes (x, y) lies on the line through (x1, y1) and (x2, y2)
        if abs(dx) > abs(dy):  # Use the axis with the larger delta for precision
            t = (x - x1) / dx
        else:
            t = (y - y1) / dy

        # Compute the matching z
        z = z1 + t * dz
        return z


def bresenham_draw2d(grid1, grid2):

    # Bresenham's line algorithm
    x1, y1 = grid1
    x2, y2 = grid2
    dx = abs(x2 - x1)
    dy = abs(y2 - y1)
    if x1 < x2:
        sx = 1
    else:
        sx = -1
    if y1 < y2:
        sy = 1
    else:
        sy = -1
    err = dx - dy

    grids = []
    while True:
        grids.append((x1, y1))
        if x1 == x2 and y1 == y2:
            break
        e2 = 2 * err
        if e2 > -dy:
            err -= dy
            x1 += sx
        if e2 < dx:
            err += dx
            y1 += sy
    return grids


def bresenham_draw3d(grid1, grid2):
    """
    Generates a list of voxels for a line segment between two points in 3D space using
    the Bresenham's Line Algorithm.

    :param p1: A tuple (x1, y1, z1) representing the start point of the line.
    :param p2: A tuple (x2, y2, z2) representing the end point of the line.
    :return: List of all voxel coordinates forming the line from p1 to p2.
    """
    x1, y1, z1 = grid1
    x2, y2, z2 = grid2

    dx = abs(x2 - x1)
    dy = abs(y2 - y1)
    dz = abs(z2 - z1)
    x_sign = 1 if x1 < x2 else -1
    y_sign = 1 if y1 < y2 else -1
    z_sign = 1 if z1 < z2 else -1

    x, y, z = x1, y1, z1
    voxels = []

    # Determine the driving axis
    if dx >= dy and dx >= dz:
        err_1 = 2 * dy - dx
        err_2 = 2 * dz - dx
        while x != x2:
            voxels.append((x, y, z))
            if err_1 > 0:
                y += y_sign
                err_1 -= 2 * dx
            if err_2 > 0:
                z += z_sign
                err_2 -= 2 * dx
            err_1 += 2 * dy
            err_2 += 2 * dz
            x += x_sign

    elif dy >= dx and dy >= dz:
        err_1 = 2 * dx - dy
        err_2 = 2 * dz - dy
        while y != y2:
            voxels.append((x, y, z))
            if err_1 > 0:
                x += x_sign
                err_1 -= 2 * dy
            if err_2 > 0:
                z += z_sign
                err_2 -= 2 * dy
            err_1 += 2 * dx
            err_2 += 2 * dz
            y += y_sign

    else:
        err_1 = 2 * dy - dz
        err_2 = 2 * dx - dz
        while z != z2:
            voxels.append((x, y, z))
            if err_1 > 0:
                y += y_sign
                err_1 -= 2 * dz
            if err_2 > 0:
                x += x_sign
                err_2 -= 2 * dz
            err_1 += 2 * dy
            err_2 += 2 * dx
            z += z_sign

    voxels.append((x2, y2, z2))  # Ensure the final point is included
    voxels = [(x, y, z, 1) for x, y, z in voxels]
    return voxels


def skimage_draw(coord1, coord2, anti_aliasing) -> List[Tuple]:
    if anti_aliasing:
        rr, cc, vals = line_aa(coord1[0], coord1[1], coord2[0], coord2[1])
    else:
        rr, cc = line(coord1[0], coord1[1], coord2[0], coord2[1])
        vals = np.ones(len(rr), dtype=np.uint8)
    return rr, cc, vals


def draw_polyline(grid_poly: np.ndarray, anti_aliasing) -> List[Tuple]:
    # Collect points of all segments
    all_points = []
    for i in range(1, len(grid_poly)):
        coord1 = grid_poly[i - 1]
        coord2 = grid_poly[i]
        rr, cc, vals = skimage_draw(coord1, coord2, anti_aliasing)
        all_points.extend(zip(rr, cc, vals))  # Collect (r, c, val) triples

    if not all_points:
        return [], [], []

    # Convert to a NumPy array
    rcv = np.array(all_points, dtype=[("r", int), ("c", int), ("val", float)])

    # Deduplicate: keep the first occurrence
    unique_rc, indices = np.unique(rcv[["r", "c"]], axis=0, return_index=True)
    unique_rr = unique_rc["r"].tolist()
    unique_cc = unique_rc["c"].tolist()
    unique_vals = rcv["val"][indices].tolist()
    return unique_rr, unique_cc, unique_vals


def find_pixels_in_bbox(bbox_in_grid):
    """
    Find all pixels within the bounding box defined by bbox_in_grid.

    Parameters:
    bbox_in_grid (numpy.ndarray): A 4x2 numpy array representing the corners of the bounding box.

    Returns:
    numpy.ndarray: An array of pixel coordinates within the bounding box.
    """

    # Ensure bbox_in_grid is a numpy array of integers
    bbox_in_grid = np.array(bbox_in_grid, dtype=np.int32)

    # Determine the bounding box extent
    min_x = np.min(bbox_in_grid[:, 0])
    max_x = np.max(bbox_in_grid[:, 0])
    min_y = np.min(bbox_in_grid[:, 1])
    max_y = np.max(bbox_in_grid[:, 1])

    # Create a mask with the size determined by the bounding box extent
    mask_width = max_x - min_x + 1
    mask_height = max_y - min_y + 1
    mask = np.zeros((mask_height, mask_width), dtype=np.uint8)

    # Shift bbox_in_grid to fit within the mask
    shifted_bbox = bbox_in_grid - [min_x, min_y]

    # Fill the polygon defined by shifted_bbox on the mask
    cv2.fillPoly(mask, [shifted_bbox], 255)

    # Find the pixel coordinates within the mask
    ys, xs = np.where(mask == 255)
    rectangle_pixels = np.column_stack((xs + min_x, ys + min_y))

    return rectangle_pixels


def find_pixels_in_buffered_polyline(polyline_in_grid, buffer_distance=1):
    """
    Find all pixels within a buffered polyline using morphological operations.

    Parameters:
    polyline_in_grid (numpy.ndarray): Nx2 numpy array representing the polyline vertices.
    buffer_distance (int): Buffer distance in pixels.

    Returns:
    numpy.ndarray: An array of pixel coordinates within the buffered polyline.
    """

    # Ensure polyline_in_grid is a numpy array of integers
    polyline_in_grid = np.array(polyline_in_grid, dtype=np.int32)

    # Determine the bounding box extent with buffer margin
    min_x = np.min(polyline_in_grid[:, 0]) - buffer_distance
    max_x = np.max(polyline_in_grid[:, 0]) + buffer_distance
    min_y = np.min(polyline_in_grid[:, 1]) - buffer_distance
    max_y = np.max(polyline_in_grid[:, 1]) + buffer_distance

    # Create a mask with the size determined by the bounding box extent
    mask_width = max_x - min_x + 1
    mask_height = max_y - min_y + 1
    mask = np.zeros((mask_height, mask_width), dtype=np.uint8)

    # Shift polyline_in_grid to fit within the mask
    shifted_polyline = polyline_in_grid - [min_x, min_y]

    # Draw the polyline on the mask
    cv2.polylines(mask, [shifted_polyline], isClosed=False, color=255, thickness=1)

    # Apply morphological dilation to create buffer effect
    if buffer_distance > 0:
        kernel_size = 2 * buffer_distance + 1
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (kernel_size, kernel_size)
        )
        mask = cv2.dilate(mask, kernel)

    # Find the pixel coordinates within the mask
    ys, xs = np.where(mask == 255)
    buffered_pixels = np.column_stack((xs + min_x, ys + min_y))

    return buffered_pixels


def proj_points_to_image(
    points: np.ndarray, patch_size=(60, 30), grid_size=0.5, image=None
):
    """
    Project the list of points to an image.

    Args:
        points: Nx2 numpy arrays.
        patch_size: Image size. Default yaw angle is 0, facing the x-axis, and the center is (0, 0).
        grid_size: Grid size in meters.

    Returns:
        image: size of patch_size / grid_size
    """
    min_y, min_x = np.round(
        np.array([-patch_size[0] / 2, -patch_size[1] / 2]) / grid_size
    ).astype(int)
    max_y, max_x = np.round(
        np.array([patch_size[0] / 2, patch_size[1] / 2]) / grid_size
    ).astype(int)
    width, hight = max_x - min_x + 1, max_y - min_y + 1
    if image is None:
        image = np.zeros((hight, width), dtype=np.uint8)

    if len(points) == 0:
        return image

    all_grids = np.round(points / grid_size).astype(int) - np.array([min_x, min_y])
    mask = np.logical_and(
        np.logical_and(0 <= all_grids[:, 1], all_grids[:, 1] < hight),
        np.logical_and(0 <= all_grids[:, 0], all_grids[:, 0] < width),
    )
    all_grids = all_grids[mask]
    image[all_grids[:, 1], all_grids[:, 0]] = 1

    # fig, ax = plt.subplots(2, 1, figsize=(10, 20))
    # ax[0].axis("equal")
    # ax[0].plot(all_grids[:, 0], all_grids[:, 1], "r.")
    # ax[1].imshow(image)
    # plt.show()

    return image


def proj_polys_to_image(
    polylines: List[np.ndarray], patch_size, grid_size, anti_aliasing, image=None
):
    """
    Project the list of polylines to an image.

    Args:
        polylines: List of polylines represented as Nx2 numpy arrays.
        patch_size: Image size. Default yaw angle is 0, facing the x-axis, and the center is (0, 0).
        grid_size: Grid size in meters.

    Returns:
        image: size of patch_size / grid_size
    """
    min_y, min_x = np.round(
        np.array([-patch_size[0] / 2, -patch_size[1] / 2]) / grid_size
    ).astype(int)
    max_y, max_x = np.round(
        np.array([patch_size[0] / 2, patch_size[1] / 2]) / grid_size
    ).astype(int)
    width, hight = max_x - min_x + 1, max_y - min_y + 1
    if image is None:
        image = np.zeros((hight, width), dtype=np.uint8)

    if len(polylines) == 0:
        return image

    all_grids = []
    for polyline in polylines:
        grid_poly = np.round(polyline / grid_size).astype(int) - np.array(
            [min_x, min_y]
        )
        rr, cc, vals = draw_polyline(grid_poly, anti_aliasing=anti_aliasing)
        all_grids.extend(list(zip(rr, cc, vals)))

    if len(all_grids) == 0:
        return image
    all_grids = np.array(all_grids)[:, :2].astype(int)
    mask = np.logical_and(
        np.logical_and(0 <= all_grids[:, 1], all_grids[:, 1] < hight),
        np.logical_and(0 <= all_grids[:, 0], all_grids[:, 0] < width),
    )
    all_grids = all_grids[mask]
    image[all_grids[:, 1], all_grids[:, 0]] = 1

    # fig, ax = plt.subplots(2, 1, figsize=(10, 20))
    # ax[0].axis("equal")
    # ax[0].plot(all_grids[:, 0], all_grids[:, 1], "r.")
    # ax[1].imshow(image)
    # plt.show()

    return image
