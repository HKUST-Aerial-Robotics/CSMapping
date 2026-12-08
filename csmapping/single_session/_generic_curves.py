"""Generic curve cleanup using repeated input observations and local geometry."""

from collections import defaultdict

import numpy as np
from scipy.spatial import cKDTree
from shapely.geometry import LineString, Point
from shapely.ops import substring

from ._topology.continuity import polish
from ._topology.corners import observation_tracks, witnesses
from ._topology.grid import Evidence as Grid
from ._topology.measure import arc_samples
from ._topology.planar import LineIndex, _erase_micro_loops, route
from ._topology.tracks import End, Evidence, connector


def _short_fragment(line, label, spatial, grid, limit):
    if line.length > limit:
        return False
    samples, _ = arc_samples(np.asarray(line.coords))
    _, _, _, visible = spatial.support(label, samples, 0.4)
    # A small curve at the boundary of observed support can still be genuine.
    if np.mean(visible) < 3:
        return False
    strong, weak = grid.votes(label, samples)
    return np.mean((strong >= 2) | (weak >= 4)) < 0.40


def _ends(paths):
    for index, path in enumerate(paths):
        if path.is_closed or path.length < 0.7:
            continue
        offset = min(1.0, path.length * 0.37)
        points = np.asarray(path.coords)
        for side, pos in enumerate((0, 1)):
            point = points[0 if pos == 0 else -1]
            center = np.asarray(path.interpolate(offset if pos == 0 else path.length - offset).coords[0])
            outward = point - center
            norm = np.linalg.norm(outward)
            if norm > 0.18:
                yield End(index, side, point, outward / norm, path.length)


def _splices(rows, label, traces, evidence, max_gap):
    shapes = [LineString(row["geom"][:, :2]) for row in rows]
    ends = list(_ends(shapes))
    if len(ends) < 2:
        return []
    tree = LineIndex(shapes)
    pairs = cKDTree([end.point for end in ends]).query_pairs(max_gap)
    proposals = []
    for i, j in sorted(pairs):
        a, b = ends[i], ends[j]
        delta = b.point - a.point
        distance = np.linalg.norm(delta)
        if distance < 0.12:
            continue
        alignment = min(a.tangent @ delta, -b.tangent @ delta) / distance
        if alignment < (0.32 if distance < 1.25 else 0.87):
            continue
        bridge = connector(a, b)
        bridge_line = LineString(bridge)
        if any(k not in (a.curve, b.curve) for k in tree.query(bridge_line, "crosses")):
            continue
        across = np.vstack((a.point - 0.35 * a.tangent, bridge, b.point - 0.35 * b.tangent))
        votes = len(witnesses(across, label, traces, tolerance=0.45))
        if votes < 2:
            # A long line can leave the field of view across different frames.
            # If there is no single full trace, require repeated local support
            # over most of a strongly aligned proposed continuation.
            if alignment < 0.94 or a.curve == b.curve:
                continue
            counts, weights, _, visible = evidence.support(label, bridge[1:-1], 0.4)
            if np.mean(counts >= 2) < 0.82 or np.mean(counts == 0) > 0.07:
                continue
            if np.mean(weights / np.maximum(visible, 1)) < 0.14:
                continue
        proposals.append((min(votes, 6) + alignment - 0.09 * distance, a, b, bridge, alignment))
    return sorted(proposals, key=lambda row: (-row[0], row[1].curve, row[2].curve))


def _connect(rows, label, traces, evidence, max_gap):
    rows = list(rows)
    while True:
        matches = _splices(rows, label, traces, evidence, max_gap)
        if not matches:
            return rows
        current = [LineString(row["geom"][:, :2]) for row in rows]
        taken = set()
        updates = {}
        removed = set()
        for _, a, b, bridge, _ in matches:
            pair = (a.curve, b.curve)
            if taken.intersection(pair):
                continue
            left = rows[a.curve]["geom"][:, :2]
            right = rows[b.curve]["geom"][:, :2]
            left = left if a.side == 1 else left[::-1]
            right = right if b.side == 0 else right[::-1]
            XY = np.vstack((left, bridge[1:-1], right if a.curve != b.curve else left[:1]))
            line = LineString(XY)
            if not line.is_simple:
                continue
            if any(
                line.crosses(other) and not any(current[k].crosses(other) for k in pair)
                for idx, other in enumerate(current)
                if idx not in pair and idx not in removed
            ):
                continue
            taken.update(pair)
            updates[a.curve] = {**rows[a.curve], "geom": XY}
            current[a.curve] = line
            if a.curve != b.curve:
                removed.add(b.curve)
        if not updates:
            return rows
        rows = [updates.get(index, row) for index, row in enumerate(rows) if index not in removed]


def _cross_sites(line):
    coords = np.asarray(line.coords)
    steps = np.diff(coords, axis=0)
    edges = [LineString((a, b)) for a, b in zip(coords[:-1], coords[1:], strict=True)]
    tree = LineIndex(edges)
    sites = []
    for i, j in tree.pairs("intersects"):
        if i + 1 >= j or (line.is_closed and i == 0 and j == len(edges) - 1):
            continue
        u, v = steps[i], steps[j]
        skew = abs(u[0] * v[1] - u[1] * v[0])
        if skew < 0.05 * np.linalg.norm(u) * np.linalg.norm(v):
            continue
        sites.extend(_points(edges[i].intersection(edges[j])))
    return sites


def _points(geometry):
    if geometry.geom_type == "Point":
        return [geometry]
    if hasattr(geometry, "geoms"):
        return [point for item in geometry.geoms for point in _points(item)]
    return []


def _passages(line, point):
    xy = np.asarray(line.coords)
    lengths = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    offset = np.r_[0.0, np.cumsum(lengths)]
    stations = []
    for index, length in enumerate(lengths):
        if length < 1e-8:
            continue
        segment = LineString(xy[index : index + 2])
        if segment.distance(point) < 1e-4:
            stations.append(float(offset[index] + segment.project(point)))
    clean = []
    for s in sorted(stations):
        if not clean or s - clean[-1] > 0.24:
            clean.append(s)
    return [
        arc_samples(
            np.asarray(substring(line, max(0.0, s - 1.2), min(line.length, s + 1.2)).coords), 0.13
        )[0]
        for s in clean
    ]


def _visible_passages(line, point, label, traces):
    """Each independent path through a crossing must be observed end to end."""
    passages = _passages(line, point)
    return bool(passages) and all(
        len(witnesses(samples, label, traces, tolerance=0.43)) >= 2 for samples in passages
    )


def _visible_self_crossing(line, point, label, traces, raw_sites):
    """One input detection must show both branches and cross itself in the same place."""
    passages = _passages(line, point)
    if len(passages) < 2:
        return False
    samples = np.concatenate(passages)
    knot = np.asarray(point.coords[0])
    complete = 0
    for _, items in traces:
        for raw in items[label]:
            if raw.query(knot)[0] > 0.45:
                continue
            offsets = raw.query(samples)[0]
            if offsets.max() > 0.45 or np.median(offsets) > 0.30:
                continue
            key = id(raw)
            if key not in raw_sites:
                path = LineString(raw.data)
                raw_sites[key] = [] if path.is_simple else _cross_sites(path)
            if any(point.distance(other) <= 0.45 for other in raw_sites[key]):
                complete += 1
                break
        if complete >= 2:
            return True
    return False


def _support(path, points, label, evidence):
    samples, _ = arc_samples(np.asarray(path.coords), 0.14)
    where = np.asarray([point.coords[0] for point in points])
    near = samples[np.linalg.norm(samples[:, None] - where[None, :], axis=2).min(axis=1) < 1.2]
    if not len(near):
        return 0.0
    strong, weak = evidence.votes(label, near)
    return float(np.mean(np.minimum(3, strong) + 0.20 * np.minimum(3, weak)))


def _node_walk(path):
    """Expose repeated junction visits without emitting every atomic segment."""
    points = np.asarray(path.coords)
    edges = [LineString((a, b)) for a, b in zip(points[:-1], points[1:], strict=True)]
    inserts = defaultdict(list)
    tree = LineIndex(edges)
    for i, j in tree.pairs("intersects"):
        if j <= i + 1:
            continue
        crossing = edges[i].intersection(edges[j])
        knots = _points(crossing)
        if crossing.geom_type == "LineString":
            knots = [Point(crossing.coords[0]), Point(crossing.coords[-1])]
        for knot in knots:
            coords = np.asarray(knot.coords[0])
            inserts[i].append((edges[i].project(knot), coords))
            inserts[j].append((edges[j].project(knot), coords))
    sequence = [points[0]]
    for i, end in enumerate(points[1:]):
        sequence.extend(point for _, point in sorted(inserts[i], key=lambda item: item[0]))
        sequence.append(end)
    stack = []
    seen = {}
    parts = []
    for point in sequence:
        key = tuple(np.round(point, 6))
        if stack and np.linalg.norm(stack[-1] - point) <= 1e-6:
            continue
        if key not in seen:
            seen[key] = len(stack)
            stack.append(point)
            continue
        start = seen[key]
        segment = np.asarray([*stack[start:], stack[start]])
        if LineString(segment).length > 1e-5:
            parts.append(segment)
        for removed in stack[start + 1 :]:
            seen.pop(tuple(np.round(removed, 6)))
        del stack[start + 1 :]
    if len(stack) >= 2:
        parts.append(np.asarray(stack))
    return parts


def _cross_repair(rows, label, traces, grid, tolerance):
    out = []
    raw_sites = {}
    for row in rows:
        line = LineString(row["geom"][:, :2])
        if line.is_simple:
            out.append(row)
            continue
        knots = _cross_sites(line)
        if knots and all(
            _visible_self_crossing(line, point, label, traces, raw_sites) for point in knots
        ):
            out.append(row)
            continue
        xy = _erase_micro_loops(row["geom"][:, :2], cap=1.40)
        if LineString(xy).is_simple:
            out.append({**row, "geom": xy})
            continue
        candidate = _node_walk(LineString(xy))
        shapes = [LineString(part) for part in candidate]
        if (
            all(shape.is_simple for shape in shapes)
            and sum(shape.length for shape in shapes) >= 0.98 * LineString(xy).length
        ):
            out.extend({**row, "geom": part} for part in candidate)
        else:
            out.append(row)
    while len(out) > 1:
        paths = [LineString(row["geom"][:, :2]) for row in out]
        tree = LineIndex(paths)
        changed = False
        for i, j in sorted((int(i), int(j)) for i, j in tree.pairs("crosses") if i < j):
            left, right = paths[i], paths[j]
            knots = _points(left.intersection(right))
            if not knots or all(
                _visible_passages(left, p, label, traces) and _visible_passages(right, p, label, traces)
                for p in knots
            ):
                continue
            candidate = route([np.asarray(left.coords), np.asarray(right.coords)], tolerance)
            shapes = [LineString(part) for part in candidate]
            if any(not shape.is_simple for shape in shapes) or len(LineIndex(shapes).pairs("crosses")):
                continue
            if sum(shape.length for shape in shapes) < 0.96 * (left.length + right.length):
                continue
            observed = [_support(shape, knots, label, grid) for shape in (left, right)]
            alternative = [_support(shape, knots, label, grid) for shape in shapes]
            if (
                not alternative
                or np.mean(alternative) < np.mean(observed) - 0.18
                or max(alternative) < 0.80
            ):
                continue
            if any(
                shape.crosses(other) and not (left.crosses(other) or right.crosses(other))
                for shape in shapes
                for k, other in enumerate(paths)
                if k not in (i, j)
            ):
                continue
            template = out[i]
            out = [row for k, row in enumerate(out) if k not in (i, j)] + [
                {**template, "geom": part} for part in candidate
            ]
            changed = True
            break
        if not changed:
            break
    return out


def refine(
    fitted, *, scene, trajectory, config, stroke_limit=2.1, max_gap=3.8, smoothing=0.36, crossings=True
):
    families = defaultdict(list)
    output = []
    for row in fitted:
        xy = row["geom"]
        if row["type"] != "vectorized" or len(xy) < 2:
            output.append(row)
            continue
        families[row["cls_name"]].append(row)
    if not families:
        return output
    frames = scene["frames"]
    spatial = Evidence(frames, trajectory, config)
    grid = (
        Grid(fitted, frames, trajectory, families, config.dataset.confid_thd)
        if stroke_limit or crossings
        else None
    )
    traces = observation_tracks(frames, trajectory, families, config.dataset.confid_thd)
    for label, rows in families.items():
        if stroke_limit:
            rows = [
                row
                for row in rows
                if not _short_fragment(LineString(row["geom"][:, :2]), label, spatial, grid, stroke_limit)
            ]
        if max_gap:
            rows = _connect(rows, label, traces, spatial, max_gap)
        if crossings:
            rows = _cross_repair(rows, label, traces, grid, 0.28)
        if smoothing:
            rows = polish(rows, label, smoothing)
        output.extend(rows)
    return output


def _coherent_support(label, samples, history, radius, max_len):
    supported = independent = 0
    for _, frame in history:
        close = False
        standalone = False
        for raw in frame[label]:
            distances = raw.query(samples)[0]
            if distances.max() > radius or np.median(distances) > 0.68 * radius:
                continue
            close = True
            if np.linalg.norm(np.diff(raw.data, axis=0), axis=1).sum() <= max_len:
                standalone = True
                break
        supported += close
        independent += standalone
    return supported, independent


def prune_short_responses(
    fitted,
    *,
    scene,
    trajectory,
    config,
    length_limit=3.2,
    min_observed=5,
    isolated_extent=0.85,
    weak_ratio=0.12,
    audit=None,
):
    """Compare each short fitted polyline with complete input detections."""
    candidates = []
    for i, row in enumerate(fitted):
        if row["type"] != "vectorized" or len(row["geom"]) < 2:
            continue
        samples, length = arc_samples(row["geom"], 0.14)
        if 1e-6 < length <= length_limit:
            candidates.append((i, row["cls_name"], samples, length))
    if not candidates:
        return fitted
    labels = {label for _, label, _, _ in candidates}
    frames = scene["frames"]
    high = observation_tracks(frames, trajectory, labels, config.dataset.confid_thd)
    weak = observation_tracks(frames, trajectory, labels, 0.30)
    spatial = Evidence(frames, trajectory, config)
    removed = set()
    for i, label, samples, length in candidates:
        _, _, _, seen = spatial.support(label, samples, 0.4)
        opportunities = float(np.quantile(seen, 0.25))
        if opportunities < min_observed:
            continue
        extent_limit = max(1.45, length * 1.85)
        count, solo = _coherent_support(label, samples, high, 0.43, extent_limit)
        if solo >= 2 or count / opportunities >= 0.35:
            continue
        faint, faint_solo = _coherent_support(label, samples, weak, 0.43, extent_limit)
        if (count < 2 and faint < 3 and faint_solo < 2) or (
            length <= isolated_extent
            and solo == 0
            and faint_solo < 2
            and count / opportunities < weak_ratio
            and faint / opportunities < 0.23
        ):
            removed.add(i)
            if audit is not None:
                audit.append(
                    {
                        "index": i,
                        "class": label,
                        "length_m": length,
                        "full_detection_views": count,
                        "weaker_full_views": faint,
                        "independent_short_views": solo,
                        "visible_views": opportunities,
                    }
                )
    return [row for i, row in enumerate(fitted) if i not in removed]
