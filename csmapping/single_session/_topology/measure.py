"""Measure geometric defects in actual map records, in world metres."""

from collections import defaultdict
from dataclasses import dataclass
from math import cos, radians

from scipy.signal import find_peaks

import numpy as np
from scipy.spatial import cKDTree
from shapely.geometry import LineString, Point

from .planar import LineIndex


def arc_samples(poly, step=0.20):
    points = np.asarray(poly)[:, :2]
    if len(points) < 2:
        return points, 0.0
    distances = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    keep = np.r_[True, np.diff(distances) > 1e-8]
    total = distances[-1]
    if total < 1e-8:
        return points[:1], 0.0
    dst = np.linspace(0, total, 1 + int(np.ceil(total / step)))
    return np.column_stack([np.interp(dst, distances[keep], points[keep, i]) for i in (0, 1)]), float(
        total
    )


def turn_stations(xy, threshold, *, wrapped=False):
    points, length = arc_samples(xy, 0.18)
    if len(points) < 8:
        return []
    n = len(points)
    step = length / (n - 1)
    k = max(2, round(0.62 / step))
    if wrapped:
        points = np.vstack((points[-k - 1 : -1], points[:-1], points[:k]))
    a, b = points[k:-k] - points[: -2 * k], points[2 * k :] - points[k:-k]
    t = np.abs(np.arctan2(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0], np.sum(a * b, axis=1)))
    peaks = find_peaks(np.pad(t, (1, 1)), height=radians(threshold), distance=round(0.58 / step))[0] - 1
    return [(float((j if wrapped else j + k) * step), points[j + k]) for j in peaks]


def shape_score(xy):
    points, L = arc_samples(xy)
    closed = L >= 1.5 and np.linalg.norm(xy[0] - xy[-1]) < 0.30
    r, z = curve_defects(points, closed)
    return r + z, r


def n_runs(mask):
    return int(np.count_nonzero(np.diff(np.r_[False, mask].astype(np.int8)) > 0))


def curve_defects(points, closed):
    span = 3
    if len(points) < span * 2 + 1:
        return 0, 0
    if closed:
        points = np.concatenate([points[-span - 1 : -1], points[:-1], points[:span]])
    a = points[span:-span] - points[: -2 * span]
    b = points[2 * span :] - points[span:-span]
    cross = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    bend = np.arctan2(cross, np.sum(a * b, axis=1))
    reversal = np.abs(bend) > np.deg2rad(108)
    # A zigzag requires two opposite turns in a short distance. A consistent
    # turn is common at a real street corner and is excluded from this count.
    positive = bend > np.deg2rad(27)
    negative = bend < -np.deg2rad(27)
    zig = np.zeros_like(positive)
    for shift in range(2, min(len(bend), 7)):
        zig[:-shift] |= (positive[:-shift] & negative[shift:]) | (negative[:-shift] & positive[shift:])
    return n_runs(reversal), n_runs(zig)


@dataclass(frozen=True)
class Endpoint:
    record: int
    side: int
    point: np.ndarray
    outward: np.ndarray


def _body_and_ends(rows):
    bodies, ends = [], []
    for index, row in rows:
        points = np.asarray(row["geom"])[:, :2]
        if row["type"] != "vectorized" or len(points) < 2 or not np.isfinite(points).all():
            continue
        geometry = LineString(points)
        bodies.append((index, geometry))
        if geometry.length < 0.70 or np.linalg.norm(points[0] - points[-1]) < 0.20:
            continue
        arm = min(0.85, geometry.length * 0.34)
        for side in (0, 1):
            at = points[0 if side == 0 else -1]
            inside = np.asarray(
                geometry.interpolate(arm if side == 0 else geometry.length - arm).coords[0]
            )
            tangent = at - inside
            length = np.linalg.norm(tangent)
            if length >= 0.24:
                ends.append(Endpoint(index, side, at, tangent / length))
    return bodies, ends


def pair_intersections(bodies):
    if not bodies:
        return []
    paths = [shape for _, shape in bodies]
    pairs = LineIndex(paths).pairs("crosses")
    return [(bodies[i][0], bodies[j][0], paths[i].intersection(paths[j])) for i, j in pairs if i < j]


def matched_gaps(ends, paths, *, max_m=3.8, min_m=0.21):
    if not ends:
        return []
    directions = cos(radians(20))
    tree = cKDTree([x.point for x in ends])
    body_tree = LineIndex([s for _, s in paths])
    choices = []
    for i, j in tree.query_pairs(max_m):
        a, b = ends[i], ends[j]
        delta = b.point - a.point
        distance = np.linalg.norm(delta)
        if a.record == b.record or distance < min_m:
            continue
        unit = delta / distance
        if min(a.outward @ unit, -b.outward @ unit) < directions:
            continue
        middle = LineString([a.point + 0.14 * delta, b.point - 0.14 * delta])
        if len(body_tree.query(middle, predicate="intersects")):
            continue
        choices.append((float(distance), i, j))
    claimed = set()
    accepted = []
    for distance, i, j in sorted(choices):
        if i not in claimed and j not in claimed:
            accepted.append((ends[i], ends[j], distance))
            claimed.update((i, j))
    return accepted


def check(vector_map):
    by_class = defaultdict(list)
    for index, row in enumerate(vector_map):
        by_class[row["cls_name"]].append((index, row))
    report = {}
    for name, rows in by_class.items():
        paths, ends = _body_and_ends(rows)
        crossing = pair_intersections(paths)
        gaps = matched_gaps(ends, paths) if name in ("boundary", "divider") else []
        self_crossing = []
        for index, body in paths:
            if not body.is_simple:
                self_crossing.append(index)
        report[name] = {
            "proper_same_class_crosses": len(crossing),
            "self_intersecting": len(self_crossing),
            "candidate_gaps": len(gaps),
            "cross_records": [[int(i), int(j)] for i, j, _ in crossing],
            "self_cross_records": self_crossing,
            "gap_records": [[a.record, b.record, round(distance, 3)] for a, b, distance in gaps],
        }
    return report
