"""Polyline geometry and coordinate transformations.

Adapted from VectorMapMerge (80897e6).
"""

from typing import List, Tuple

import numpy as np
import open3d as o3d
from scipy.interpolate import interp1d
from shapely.geometry import MultiPoint, Point, Polygon
from shapely.ops import unary_union


def dist2segment(points, start, end):
    # distance from points to a line segment
    if np.allclose(start, end):
        return np.sum((points - start) ** 2, axis=1)

    d = np.divide(end - start, np.sqrt(np.sum((end - start) ** 2)))

    max_p1 = np.dot(start - points, d).max()
    max_p2 = np.dot(points - end, d).max()

    return (
        max(max_p1, max_p2, 0) ** 2
        + np.cross(points - np.expand_dims(start, 0), np.expand_dims(d, 0)) ** 2
    )


def rdp_simpl(points, threshold, dist2_fun=dist2segment):
    """Ramer-Douglas-Peucker keep mask. Iterative, so long chains cannot exceed Python's recursion
    limit; the result equals the original recursive split order exactly."""
    if points.shape[0] <= 2:
        return np.array([True] * points.shape[0])
    points = points[:, :2]
    keep = np.zeros(points.shape[0], dtype=bool)
    keep[[0, -1]] = True
    stack = [(0, points.shape[0] - 1)]
    while stack:
        lo, hi = stack.pop()
        if hi - lo < 2:
            continue
        d = dist2_fun(points[lo + 1:hi], points[lo], points[hi])
        i = int(np.argmax(d)) + 1
        if d[i - 1] > threshold**2:
            keep[lo + i] = True
            stack.extend(((lo, lo + i), (lo + i, hi)))
    return keep


def voxel_downsample(points, resolution):
    shape2d = False
    if points.shape[1] == 2:
        points = np.concatenate([points, np.ones((points.shape[0], 1))], axis=1)
        shape2d = True
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    pcd = pcd.voxel_down_sample(resolution)
    if shape2d:
        return np.asarray(pcd.points)[:, :2]
    return np.asarray(pcd.points)


def pnt2line(p, segment):
    """
    Usage
    -----
    Point to segment distance between point p and segment delimited by s1 and s2
    """
    if np.linalg.norm(segment[0] - segment[1], 1) < 1e-6:
        return np.linalg.norm(p - segment[0]), segment[0]
    line_vec = segment[1] - segment[0]
    pnt_vec = p - segment[0]
    u = np.dot(pnt_vec, line_vec) / np.dot(line_vec, line_vec)

    if u < 0.0:
        nearest = segment[0]
    elif u > 1.0:
        nearest = segment[1]
    else:
        nearest = segment[0] + u * line_vec
    dpl = np.linalg.norm(p - nearest)

    return dpl, nearest


def pnt2traj(p, traj):
    """
    Usage
    -----
    Point to trajectory distance between point p and the trajectory t.
    The Point to trajectory distance is the minimum of point-to-segment distance between p and all segment s of t
    return the distance, the nearest point and the segment index
    """
    nearest_dpl = float("inf")
    nearest_pt = None
    seg_idx = -1
    for i in range(len(traj) - 1):
        dpl, nearest_p = pnt2line(p, traj[i : i + 2])
        if dpl < nearest_dpl:
            nearest_dpl = dpl
            nearest_pt = nearest_p
            seg_idx = i
    return nearest_dpl, nearest_pt, seg_idx


def culmulative_length(line: np.ndarray):
    return np.cumsum(
        [0] + [np.linalg.norm(line[i] - line[i + 1]) for i in range(line.shape[0] - 1)]
    )


def compute_length(line):
    if len(line) == 0:
        return 0
    if isinstance(line, np.ndarray):
        return np.sum(
            [np.linalg.norm(line[i] - line[i + 1]) for i in range(line.shape[0] - 1)]
        )
    elif isinstance(line, list):
        return np.sum([compute_length(_) for _ in line if isinstance(_, np.ndarray)])


def interp_poly_r(polyline, resolution, return_index=False):
    """
    Resample a polyline at a defined resolution. Keep the original points if the resolution is too high.

    Parameters:
    - polyline: np.ndarray of shape (N, d) representing the polyline points.
    - resolution: float, the distance between two consecutive points after resampling.

    Returns:
    - resampled_polyline: np.ndarray of shape (M, d) representing the resampled polyline.
    """

    N, d = polyline.shape
    if N <= 1:
        return polyline
    resampled_polyline = [polyline[0]]
    index = [0]

    for i in range(1, N):
        segment = polyline[i] - resampled_polyline[-1]
        segment_length = np.linalg.norm(segment)

        if segment_length > resolution:
            direction = segment / segment_length
            num_points = int(np.floor(segment_length / resolution))

            for j in range(num_points):
                resampled_polyline.append(
                    resampled_polyline[-1] + direction * resolution
                )
                index.append(i - 1)

        resampled_polyline.append(polyline[i])
        index.append(i - 1)

    resampled_polyline = np.array(resampled_polyline)
    index = np.array(index)
    if return_index:
        return resampled_polyline, index

    # Visualize the resampled polyline and the original polyline
    # import matplotlib.pyplot as plt
    # plt.plot(polyline[:, 0], polyline[:, 1], 'b-')
    # plt.plot(resampled_polyline[:, 0], resampled_polyline[:, 1], 'r.')
    # plt.show()

    return resampled_polyline


def interp_poly_param_with_r(points, parameters, resolution):
    """
    Resample a polyline at a defined resolution. Keep the original points if the resolution is too low.
    parameters: N
    """
    lengths = culmulative_length(points)
    N = int(lengths[-1] / resolution)
    if N <= 1 or points.shape[0] <= 1:
        return points, parameters
    interp_func_points = interp1d(
        lengths, points, axis=0, kind="linear", fill_value="extrapolate"
    )
    interp_func_parameters = interp1d(
        lengths, parameters, kind="linear", fill_value="extrapolate"
    )
    new_lengths = np.linspace(0, lengths[-1], N)
    new_points = interp_func_points(new_lengths)
    new_parameters = interp_func_parameters(new_lengths)
    return new_points, new_parameters


def downsample_points(points: np.ndarray, voxel_size: float) -> np.ndarray:
    pcd = o3d.geometry.PointCloud()
    point_is_2d = points.shape[1] == 2
    if point_is_2d:
        points = np.concatenate([points, np.zeros((points.shape[0], 1))], axis=1)
    pcd.points = o3d.utility.Vector3dVector(points)
    downpcd = pcd.voxel_down_sample(voxel_size=voxel_size)
    points = np.array(downpcd.points)
    if point_is_2d:
        points = points[:, :2]
    return points


def convex_hull_shapely(points: np.ndarray) -> np.ndarray:
    """
    Compute the convex hull of a point set with shapely; return the M x 2 hull vertices.

    Args:
        points: (N, 2) numpy array of N 2D points.
    Returns:
        hull_coords: (M, 2) numpy array of hull polygon vertices, clockwise or counterclockwise.
    """
    # 1) Convert the points to a shapely MultiPoint
    mp = MultiPoint([Point(p[0], p[1]) for p in points])

    # 2) Compute the shapely convex hull
    hull = mp.convex_hull  # hull is a Polygon, or a Point/LineString, etc.

    if isinstance(hull, Polygon):
        # hull.exterior.coords: shapely coordinate sequence of the outer boundary
        hull_coords = np.array(hull.exterior.coords)
    else:
        # If all points are collinear or there is one point, the hull is not a polygon
        # In that case, return the input points
        hull_coords = points

    return hull_coords


def alpha_shape(points: np.ndarray, alpha: float = 1.0) -> np.ndarray:
    """
    Compute the concave hull of a point set with an alpha shape; return the M x 2 polygon vertices.
    Note: shapely has no official concave hull API; this is a sample implementation (triangulation + filtering).

    Args:
        points: (N, 2) numpy array of N 2D points.
        alpha: float. Smaller values give a more concave shape that fits the points closer. Too small gives fragments or no polygon.
    Returns:
        hull_coords: (M, 2) numpy array of concave hull polygon vertices.
    Reference: https://gist.github.com/dwyerk/10561690
    """
    if len(points) < 4:
        # Too few points to form a real concave polygon
        return convex_hull_shapely(points)

    # Build the MultiPoint
    pts = [Point(p[0], p[1]) for p in points]
    mp = MultiPoint(pts)

    # Compute the Delaunay triangulation (shapely>=2.0 triangulate, or another library)
    from shapely.ops import triangulate

    triangles = triangulate(mp)

    # Filter each triangle by its circumradius (the basic alpha shape idea)
    def triangle_area_to_edge(tri: Polygon) -> float:
        """
        For triangle tri, the alpha shape measures by edge length.
        Here we use the circumradius (or longest edge) as an approximation.
        This sample approximates the circumradius by area / semi-perimeter. (Implement your own for more precision.)
        """
        coords = list(tri.exterior.coords)
        a = Point(coords[0]).distance(Point(coords[1]))
        b = Point(coords[1]).distance(Point(coords[2]))
        c = Point(coords[2]).distance(Point(coords[0]))
        s = (a + b + c) / 2.0
        area = tri.area
        # Circumradius R = a*b*c / (4*Area) also works
        # For brevity, area/s gives the inradius (not the circumradius)
        # Use the circumradius R for a more precise check
        return a * b * c / (4.0 * area) if area != 0 else 999999.9

    # Drop triangles with circumradius > 1/alpha; keep those with radius < 1/alpha
    filtered = []
    for tri in triangles:
        if tri.area == 0:
            continue
        R = triangle_area_to_edge(tri)  # Circumradius (or another measure)
        if R < 1.0 / alpha:
            filtered.append(tri)

    # Union the remaining triangles, then polygonize
    merged = unary_union(filtered)
    if merged.geom_type == "Polygon":
        polygons = [merged]
    else:
        # MultiPolygon: keep only the largest one
        polygons = list(merged.geoms)
        polygons.sort(key=lambda p: p.area, reverse=True)

    # Return the largest polygon
    if len(polygons) == 0:
        return convex_hull_shapely(points)
    hull = polygons[0]

    hull_coords = np.array(hull.exterior.coords)
    return hull_coords


def concave_hull_shapely(points: np.ndarray, alpha: float = 1.0) -> np.ndarray:
    """
    Wrapper: compute the concave hull with alpha_shape() and return its coordinates.
    """
    return alpha_shape(points, alpha=alpha)


def find_longest_subseq(mask: List):
    # find the longest subsequence with consecutive angles larger than min_angle
    n = len(mask)
    longest_subsequence = []
    cur_subsequence = []
    for j in range(n):
        if mask[j]:
            cur_subsequence.append(j)
            if len(cur_subsequence) > len(longest_subsequence):
                longest_subsequence = cur_subsequence
        else:
            cur_subsequence = []
    return longest_subsequence
