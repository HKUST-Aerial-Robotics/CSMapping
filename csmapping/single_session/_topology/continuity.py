"""Stabilize the topology and short-scale shape of mapped road strokes."""

import numpy as np
from scipy.ndimage import gaussian_filter1d
from shapely.geometry import LineString
from shapely.ops import linemerge, unary_union

from .measure import _body_and_ends, matched_gaps, pair_intersections
from .measure import arc_samples, curve_defects
from .planar import route


def _row(name, points):
    return {"cls_name": name, "type": "vectorized", "geom": points}


def _connector(a, b):
    length = np.linalg.norm(b.point - a.point)
    control0 = a.point + (length / 3) * a.outward
    control1 = b.point + (length / 3) * b.outward
    t = np.linspace(0, 1, max(6, round(length / 0.15) + 1))[:, None]
    return (
        (1 - t) ** 3 * a.point
        + 3 * (1 - t) ** 2 * t * control0
        + 3 * t**2 * (1 - t) * control1
        + t**3 * b.point
    )


def extend_geometric(rows, name, max_gap, *, barriers=()):
    """Eliminate isolated, tangent-compatible gaps without crossing other tracks."""
    if name == "ped_crossing" or max_gap <= 0:
        return rows
    rows = list(rows)
    while True:
        bodies, ends = _body_and_ends(list(enumerate(rows)))
        pairs = matched_gaps(ends, bodies, max_m=max_gap)
        if not pairs:
            break
        matched = False
        for a, b, gap in pairs:
            before = rows[a.record]["geom"][:, :2]
            after = rows[b.record]["geom"][:, :2]
            p = before if a.side == 1 else before[::-1]
            q = after if b.side == 0 else after[::-1]
            bridge = _connector(a, b)
            if barriers and any(LineString(bridge).crosses(edge) for edge in barriers):
                continue
            proposed = np.vstack((p, bridge[1:-1], q))
            new = LineString(proposed)
            if not new.is_simple or any(
                new.crosses(track) for i, track in bodies if i not in (a.record, b.record)
            ):
                continue
            rows[a.record] = {**rows[a.record], "geom": proposed}
            rows.pop(b.record)
            matched = True
            break
        if not matched:
            break
    return rows


def _shape_count(xy):
    points, length = arc_samples(xy)
    closed = length >= 1.5 and np.linalg.norm(points[0] - points[-1]) < 0.30
    return curve_defects(points, closed)


def _smooth_wiggle(xy, sigma, cap):
    points, length = arc_samples(xy, 0.15)
    if len(points) < 5:
        return xy
    close = np.linalg.norm(points[0] - points[-1]) <= 0.10
    if close:
        points = points[:-1]
    dx = length / (len(points) if close else len(points) - 1)
    anchored = points - points[0]
    smooth = gaussian_filter1d(anchored, sigma / dx, axis=0, mode="wrap" if close else "nearest")
    delta = smooth - anchored
    distance = np.linalg.norm(delta, axis=1)
    delta *= np.minimum(1, cap / np.maximum(distance, 1e-9))[:, None]
    if not close:
        samples = np.minimum(np.arange(len(points)), np.arange(len(points))[::-1])
        delta *= np.minimum(1, samples * dx / 0.54)[:, None]
    result = points + delta
    return np.vstack((result, result[0])) if close else result


def polish(rows, name, max_move):
    """Resolve obvious short alternations while preserving neighboring strokes."""
    rows = list(rows)
    for i, row in enumerate(rows):
        xy = row["geom"][:, :2]
        prior = LineString(xy)
        old_score = _shape_count(xy)
        if not sum(old_score) or not prior.is_simple or prior.length < 1.55:
            continue
        neighbors = [
            LineString(other["geom"][:, :2])
            for j, other in enumerate(rows)
            if j != i and prior.distance(LineString(other["geom"][:, :2])) < max_move + 0.30
        ]
        best = xy
        best_score = (old_score[1] + old_score[0], old_score[0])
        for sigma in (0.49, 0.72, 0.95, 1.17, 1.45):
            for cap in (max_move * 0.61, max_move):
                proposal = _smooth_wiggle(xy, sigma, cap)
                shape = LineString(proposal)
                if not shape.is_simple or any(
                    shape.crosses(other) and not prior.crosses(other) for other in neighbors
                ):
                    continue
                rev, zig = _shape_count(proposal)
                if (rev + zig, rev) < best_score:
                    best_score = (rev + zig, rev)
                    best = proposal
                    if rev + zig == 0:
                        break
            if best_score[0] == 0:
                break
        if best is not xy:
            rows[i] = {**row, "geom": best}
    return rows


def _noded_parts(geometry):
    if geometry.geom_type == "LineString":
        return [geometry] if geometry.length > 1e-6 else []
    return [child for child in geometry.geoms if child.geom_type == "LineString" and child.length > 1e-6]


def finish_crossings(rows, name):
    """Keep only simple arcs and a common topology node for supported touches."""
    bodies, _ = _body_and_ends(list(enumerate(rows)))
    crossing = pair_intersections(bodies)
    if not crossing and all(geom.is_simple for _, geom in bodies):
        return rows
    paths = [g for _, g in bodies]
    for radius in (0.40, 0.61, 0.90):
        candidate = route([np.asarray(g.coords) for g in paths], radius)
        stitched = [_row(name, xy) for xy in candidate]
        lines, _ = _body_and_ends(list(enumerate(stitched)))
        if not pair_intersections(lines) and all(g.is_simple for _, g in lines):
            return stitched
    # Rare numerical loops still become plain simple arcs; all incident geometry remains in the union.
    elements = _noded_parts(unary_union(paths))
    if len(elements) > 1:
        merged = linemerge(elements)
        elements = [
            piece
            for track in _noded_parts(merged)
            for piece in ([track] if track.is_simple else _noded_parts(unary_union(track)))
        ]
    return [_row(name, np.asarray(arc.coords)) for arc in elements]


def _clean_small(rows, threshold):
    if threshold <= 0:
        return rows
    return [row for row in rows if LineString(row["geom"][:, :2]).length >= threshold]


def refine(
    fitted,
    *,
    scene,
    trajectory,
    config,
    gaps=3.8,
    floor=(1.30, 1.30, 2.15),
    bend_shift=0.42,
    crosswalk_shift=0.32,
):
    classes = ("divider", "boundary", "ped_crossing")
    out = [row for row in fitted if row["type"] != "vectorized"]
    for name, minimum in zip(classes, floor, strict=True):
        rows = [row for row in fitted if row["type"] == "vectorized" and row["cls_name"] == name]
        rows = finish_crossings(rows, name)
        rows = extend_geometric(rows, name, gaps)
        rows = _clean_small(rows, minimum)
        rows = polish(rows, name, crosswalk_shift if name == "ped_crossing" else bend_shift)
        rows = finish_crossings(rows, name)
        rows = extend_geometric(rows, name, gaps)
        out.extend(_clean_small(rows, minimum))
    return out
