"""Extend latent road tracks when multiple observations witness the connection."""

from collections import defaultdict
from dataclasses import dataclass
import math

import networkx as nx
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree
from shapely.geometry import LineString

from .planar import _arclength, _at, route, LineIndex


@dataclass(frozen=True)
class End:
    curve: int
    side: int
    point: np.ndarray
    tangent: np.ndarray
    length: float


def resample(xy, step=0.19):
    arc = _arclength(xy)
    count = max(2, int(np.ceil(arc[-1] / step)) + 1)
    grid = np.linspace(0.0, arc[-1], count)
    return np.column_stack([np.interp(grid, arc, xy[:, i]) for i in range(2)])


class Evidence:
    def __init__(self, frames, trajectory, config, conf_low=0.20):
        self.half = np.asarray(config.dataset.patch_size)[::-1] / 2.0 - 0.12
        clouds = defaultdict(list)
        owner = defaultdict(list)
        conf = defaultdict(list)
        for t, (frame, pose) in enumerate(zip(frames, trajectory, strict=True)):
            for row in frame:
                score = row.get("confidence", 1.0)
                if score < conf_low or len(row["geom"]) < 2:
                    continue
                xy = np.asarray(row["geom"])[:, :2] @ pose[:2, :2].T + pose[:2, 3]
                points = resample(xy, 0.17)
                cls = row["cls_name"]
                clouds[cls].append(points)
                owner[cls].append(np.full(len(points), t, dtype=int))
                conf[cls].append(np.full(len(points), score))
        self.footprint = [(pose[:2, 3], pose[:2, :2]) for pose in trajectory]
        self.data = {
            cls: (cKDTree(np.concatenate(cloud)), np.concatenate(owner[cls]), np.concatenate(conf[cls]))
            for cls, cloud in clouds.items()
        }

    def support(self, cls, xy, radius):
        visible = np.zeros(len(xy), dtype=int)
        for center, rot in self.footprint:
            visible += np.all(np.abs((xy - center) @ rot) < self.half, axis=1)
        counts = np.zeros(len(xy), dtype=int)
        weights = np.zeros(len(xy))
        strong = np.zeros(len(xy), dtype=int)
        if cls not in self.data:
            return counts, weights, strong, visible
        tree, owner, conf = self.data[cls]
        nearby = tree.query_ball_point(xy, radius)
        for k, hits in enumerate(nearby):
            if hits:
                unique, inverse = np.unique(owner[hits], return_inverse=True)
                max_score = np.zeros(len(unique))
                np.maximum.at(max_score, inverse, conf[hits])
                counts[k] = len(unique)
                weights[k] = max_score.sum()
                strong[k] = np.count_nonzero(max_score >= 0.5)
        return counts, weights, strong, visible


def endpoints(paths):
    ends = []
    for i, xy in enumerate(paths):
        arc = _arclength(xy)
        if arc[-1] < 0.55 or np.linalg.norm(xy[0] - xy[-1]) < 0.32:
            continue
        for side in (0, 1):
            points = xy[::-1] if side else xy
            tangent = points[0] - _at(points, _arclength(points), min(1.36, arc[-1] * 0.85))
            if np.linalg.norm(tangent) > 0.23:
                ends.append(End(i, side, points[0], tangent / np.linalg.norm(tangent), arc[-1]))
    return ends


def connector(a, b):
    length = np.linalg.norm(b.point - a.point)
    t = np.linspace(0.0, 1.0, max(4, int(np.ceil(length / 0.15)) + 1))[:, None]
    p = a.point + (0.34 * length) * a.tangent
    q = b.point + (0.34 * length) * b.tangent
    return (1 - t) ** 3 * a.point + 3 * (1 - t) ** 2 * t * p + 3 * (1 - t) * t**2 * q + t**3 * b.point


def depair(
    paths,
    cls,
    evidence,
    *,
    cap=4.6,
    radius=0.45,
    support=0.18,
    minimum=2,
    weak=0.0,
    extended=False,
    barriers=None,
):
    """Score endpoint pairs from direction, visibility, and confidence-weighted support."""
    ends = endpoints(paths)
    if len(ends) < 2:
        return paths, []
    hits = cKDTree([end.point for end in ends]).query_pairs(cap)
    graph = nx.Graph()
    lines = [LineString(xy) for xy in paths]
    tree = LineIndex(lines)
    for i, j in sorted(hits):
        a, b = ends[i], ends[j]
        if a.curve == b.curve:
            continue
        delta = b.point - a.point
        distance = float(np.linalg.norm(delta))
        if distance < 0.12:
            continue
        axis = delta / distance
        angle = min(a.tangent @ axis, -b.tangent @ axis, -a.tangent @ b.tangent)
        # Longer gaps need better collinearity than short transitions through noisy endpoints.
        if angle < math.cos(math.radians(41.0 if distance < 1.3 else 29.0)):
            continue
        if distance > 5.8 and (not extended or angle < 0.955):
            continue
        lateral = max(abs(np.linalg.det(np.vstack([end.tangent, delta]))) for end in (a, b))
        lateral_cap = (0.40 if cls == "divider" else 0.55) + 0.07 * distance
        if lateral > lateral_cap:
            continue
        path = connector(a, b)
        line = LineString(path)
        if barriers is not None and len(barriers.query(line, predicate="crosses")):
            continue
        crossings = tree.query(line, predicate="crosses")
        if any(k not in (a.curve, b.curve) for k in crossings):
            continue
        n, score, strong, visible = evidence.support(cls, path[1:-1], radius)
        available = np.maximum(1, visible)
        floor = min(minimum, max(1, int(np.max(available)) // 4))
        good = (n >= floor) & ((score / available >= support) | (strong >= 3))
        if distance > 5.8 and (
            np.mean(good) < 0.85 or np.mean(n == 0) > 0.05 or np.mean(score / available) < 0.125
        ):
            continue
        if np.mean(good) < 0.72 or np.mean(n == 0) > 0.15:
            if not (
                weak
                and distance <= weak
                and angle >= 0.95
                and np.mean(n >= 1) >= 0.72
                and np.mean(score / available) >= 0.65 * support
            ):
                continue
        val = 2.7 * np.mean(score / available) + 0.5 * float(np.mean(good)) + angle - 0.12 * distance
        if val > 0.5:
            graph.add_edge(i, j, weight=float(val), path=path)
    if not graph.edges:
        return paths, []
    matches = nx.max_weight_matching(graph, weight="weight")
    follow, bridges = {}, []
    # Eliminate crossings between independent connectors before assembling curves.
    matches = sorted(
        (tuple(sorted(pair)) for pair in matches), key=lambda x: graph.edges[x]["weight"], reverse=True
    )
    for i, j in matches:
        a, b = ends[i], ends[j]
        path = graph.edges[i, j]["path"]
        line = LineString(path)
        if any(line.crosses(earlier) for earlier in bridges):
            continue
        bridges.append(line)
        left, right = (a.curve, a.side), (b.curve, b.side)
        follow[left], follow[right] = (right, path), (left, path[::-1])
    result, used = [], set()
    starts = [(i, s) for i in range(len(paths)) for s in (0, 1) if (i, s) not in follow]
    starts.extend((i, 0) for i in range(len(paths)))
    for seed in starts:
        parts = []
        while seed[0] not in used:
            k, side = seed
            used.add(k)
            parts.append(paths[k][::-1] if side else paths[k])
            out = (k, 1 - side)
            if out not in follow:
                break
            seed, path = follow[out]
            parts.append(path[1:] if seed[0] in used else path[1:-1])
        if parts:
            result.append(np.concatenate(parts))
    return result, bridges


def smooth(xy, strength=0.43, cap=0.29):
    if strength <= 0 or _arclength(xy)[-1] < 1.2:
        return xy
    points = resample(xy)
    closed = np.linalg.norm(points[0] - points[-1]) <= 0.03
    if closed:
        points = points[:-1]
    if len(points) < 4:
        return xy
    sigma = strength / 0.19
    filtered = gaussian_filter1d(points, sigma, axis=0, mode="wrap" if closed else "nearest")
    delta = filtered - points
    norm = np.linalg.norm(delta, axis=1)
    delta *= np.minimum(1.0, cap / np.maximum(norm, 1e-6))[:, None]
    xy = points + delta
    if closed:
        return np.vstack([xy, xy[0]])
    fade = np.minimum(1.0, np.minimum(np.arange(len(points)), np.arange(len(points))[::-1]) * 0.29)
    return points + delta * fade[:, None]


def unsupported_short(points, category, evidence):
    length = _arclength(points)[-1]
    if length >= 2.1:
        return False
    if length < 0.34:
        return True
    counts, weights, strong, visible = evidence.support(category, resample(points), 0.38)
    supported = (strong >= 2) | ((counts >= 3) & (weights / np.maximum(1, visible) >= 0.12))
    return np.mean(supported) < 0.5 and np.mean(visible) >= 3.0


def correct_locked(fitted, frames, trajectory, config):
    """Route and smooth the observed roads before fine topology refinement."""
    classes = ("boundary", "divider", "ped_crossing")
    keep = [row for row in fitted if row["cls_name"] not in classes or row["type"] != "vectorized"]
    evidence = Evidence(frames, trajectory, config)
    for category in classes:
        paths = [
            row["geom"][:, :2]
            for row in fitted
            if row["type"] == "vectorized" and row["cls_name"] == category
        ]
        if not paths:
            continue
        paths = route(paths, 0.44)
        if category != "ped_crossing":
            paths, _ = depair(paths, category, evidence, cap=4.3, support=0.15, weak=1.15)
        accepted = [xy for xy in paths if not unsupported_short(xy, category, evidence)]
        polished = [smooth(xy, strength=0.45, cap=0.26) for xy in accepted]
        if polished:
            keep.extend(
                {"cls_name": category, "type": "vectorized", "geom": xy}
                for xy in route(polished, 0.44)
            )
    return keep
