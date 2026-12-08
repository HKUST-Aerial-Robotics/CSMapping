"""Consolidate close fitted tracks using repeated independent observations."""

from collections import defaultdict

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree
from shapely.geometry import LineString, Point

try:
    from shapely import get_coordinates, line_interpolate_point, line_locate_point, points
except ImportError:
    line_locate_point = None

from .measure import arc_samples, curve_defects
from .planar import LineIndex


def _project(line, samples):
    if line_locate_point is not None:
        stations = line_locate_point(line, points(samples))
        return stations, get_coordinates(line_interpolate_point(line, stations))
    stations = np.array([line.project(Point(sample)) for sample in samples])
    return stations, np.array([line.interpolate(station).coords[0] for station in stations])


def _match(candidate, reference, width, broad):
    resolution = 0.30 if broad else 0.18
    samples, length = arc_samples(np.asarray(candidate.coords), resolution)
    stations, nearest = _project(reference, samples)
    distances = np.linalg.norm(samples - nearest, axis=1)
    median = float(np.median(distances))
    if np.quantile(distances, 0.9) > width or median > 0.85 * width:
        return None
    if broad:
        span = np.quantile(stations, 0.9) - np.quantile(stations, 0.1)
        steps = np.diff(stations)
        if (
            not 0.68 * length <= span <= 0.99 * length
            or np.quantile(distances, 0.98) > 1.25 * width
            or max(np.mean(steps >= -0.04), np.mean(steps <= 0.04)) < 0.87
        ):
            return None
        # Preserve the 18 cm ranking sample grid for both proposals.
        samples = arc_samples(np.asarray(candidate.coords), 0.18)[0]
        _, nearest = _project(reference, samples)
        return float(np.median(np.linalg.norm(samples - nearest, axis=1)))

    if not 0.83 * length <= np.ptp(stations) <= 1.22 * length:
        return None
    if stations[0] > stations[-1]:
        stations = stations[::-1]
    return median if np.mean(np.diff(stations) >= -0.02) >= 0.91 else None


def _trees(frames, threshold):
    for frame in frames:
        indexed = defaultdict(list)
        owners = defaultdict(list)
        for i, row in enumerate(frame):
            if row.get("confidence", 1.0) < threshold:
                continue
            xy, length = arc_samples(row["geom"], 0.045)
            if length >= 0.05:
                indexed[row["cls_name"]].append(xy)
                owners[row["cls_name"]].extend([i] * len(xy))
        yield {
            category: (cKDTree(xy), xy, np.asarray(owners[category]))
            for category, alternatives in indexed.items()
            if len(xy := np.vstack(alternatives))
        }


def _frame_support(a, b, trees, trajectory, extent, category, *, station_detail=False):
    separation = np.linalg.norm(b - a, axis=1)
    one, two, visible = (np.zeros(len(a), dtype=int) for _ in range(3))
    comparisons = [[] for _ in a]
    if station_detail:
        short_only = np.zeros(len(a), dtype=int)
        long_only = np.zeros(len(a), dtype=int)
        full_trace = 0
    for pose, index in zip(trajectory, trees, strict=True):
        xy, rot = pose[:2, 3], pose[:2, :2]
        left, right = ((path - xy) @ rot for path in (a, b))
        at = np.flatnonzero(
            (np.abs(left) <= extent).all(axis=1)
            & (np.abs(right) <= extent).all(axis=1)
            & (separation >= 0.09)
        )
        visible[at] += 1
        if not len(at) or category not in index:
            continue
        tree, raw, identities = index[category]
        d1, k1 = tree.query(left[at])
        d2, k2 = tree.query(right[at])
        lateral = np.sum((raw[k2] - raw[k1]) * (right[at] - left[at]), axis=1) / separation[at]
        margin = np.minimum(0.34, 0.12 + 0.55 * separation[at])
        same = (
            (identities[k1] == identities[k2])
            & (np.minimum(d1, d2) <= 0.36)
            & (np.maximum(d1, d2) <= 0.46 + separation[at])
        )
        distinct = (
            (identities[k1] != identities[k2])
            & (d1 <= margin)
            & (d2 <= margin)
            & (lateral >= np.maximum(0.13, 0.5 * separation[at]))
        )
        one[at[same]] += 1
        two[at[distinct]] += 1
        if station_detail:
            short_only[at[(d1 <= 0.30) & (d2 > 0.35)]] += 1
            long_only[at[(d2 <= 0.30) & (d1 > 0.35)]] += 1
            _, trace_counts = np.unique(identities[k1[same]], return_counts=True)
            full_trace += bool(len(trace_counts) and trace_counts.max() >= 0.85 * len(a))
        for i, short, long in zip(at, d1, d2, strict=True):
            if min(short, long) <= 0.42:
                comparisons[i].append(short - long)
    counts = one + two
    established = (visible >= 2) & (counts >= 2)
    established_count = int(established.sum())
    choices = [np.median(values) for values in comparisons if values]
    result = {
        "covered_stations": established_count,
        "coverage": established_count / max(1, int((visible >= 2).sum())),
        "one_share": int((established & (one >= 0.68 * counts)).sum()) / max(1, established_count),
        "two_share": int((established & (two >= 0.55 * counts)).sum()) / max(1, established_count),
        "center_preference_m": float(np.median(choices)) if choices else None,
    }

    if station_detail:
        result.update(
            visible=visible,
            shared=one,
            distinct=two,
            short_only=short_only,
            long_only=long_only,
            full_trace=full_trace,
        )
    return result


def _overlap(reference, samples, stations, start, stop, spacing, *, stable=False):
    order = np.argsort(stations, kind="stable" if stable else "quicksort")
    grid = np.linspace(start, stop, 1 + int(np.ceil((stop - start) / spacing)))
    arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(reference, axis=0), axis=1))]
    base = np.column_stack([np.interp(grid, arc, reference[:, i]) for i in (0, 1)])
    other = np.column_stack([np.interp(grid, stations[order], samples[order, i]) for i in (0, 1)])
    return order, grid, arc, base, other - base


def _splice(longer, shorter, weight, limit):
    xy = np.asarray(longer.coords)
    if weight == 0:
        return xy
    short, length = arc_samples(np.asarray(shorter.coords), 0.22)
    s, _ = _project(longer, short)
    if s[-1] < s[0]:
        s, short = s[::-1], short[::-1]
    first, last = float(s[0]), float(s[-1])
    if last - first < 0.75 * length:
        return None
    _, dst, arc, a, delta = _overlap(xy, short, s, first, last, 0.22)
    displacement = np.linalg.norm(delta, axis=1)
    if (displacement > limit).mean() > 0.16:
        return None
    amount = np.minimum(dst - first, last - dst) / min(0.88, (last - first) * 0.22)
    if first < 0.1:
        amount = (last - dst) / 0.88
    amount = np.clip(amount, 0, 1) * np.minimum(1.0, 0.95 * limit / np.maximum(displacement, 1e-6))
    result = np.concatenate(
        (xy[arc < first - 1e-8], a + (weight * amount)[:, None] * delta, xy[arc > last + 1e-8])
    )
    return result if LineString(result).is_simple else None


def _proposals(roads, width, broad=False):
    tree = LineIndex(roads)
    kept = set()
    for i in sorted(range(len(roads)), key=lambda k: (-roads[k].length, k)):
        nearby = kept.intersection(tree.query(roads[i].buffer(width), "intersects"))
        primary = []
        for j in nearby:
            if roads[j].length >= roads[i].length + 0.15:
                median = _match(roads[i], roads[j], width, broad)
                if median is not None:
                    primary.append((median, j))
        if primary:
            median, j = min(primary)
            yield i, j, median
        else:
            kept.add(i)


def _interferes(shape, neighbors):
    return any(shape.crosses(other) or shape.intersection(other).length > 1e-5 for other in neighbors)


def _safe_splice(earlier, candidate, weight, limit, neighbors):
    prior = np.asarray(earlier.coords)
    closed = np.linalg.norm(prior[0] - prior[-1]) < 0.30
    before = curve_defects(arc_samples(prior)[0], closed)
    for strength in (weight, 0.64 * weight, 0.36 * weight):
        if strength == 0:
            break
        path = _splice(earlier, candidate, strength, limit)
        if path is None:
            continue
        shape = LineString(path)
        after = curve_defects(arc_samples(path)[0], closed)
        if any(a > b for a, b in zip(after, before, strict=True)):
            continue
        if _interferes(shape, neighbors):
            continue
        return path
    # Matching observations establish one track even if its reference cannot
    # shift without making a kink or passing through a neighbor.
    return prior


def _partial_match(shorter, longer, trees, trajectory, extent, neighbors):
    samples, length = arc_samples(np.asarray(shorter.coords), 0.18)
    stations, nearby = _project(longer, samples)
    separation = np.linalg.norm(samples - nearby, axis=1)
    if (
        np.quantile(separation, 0.90) > 0.64
        or separation.max() > 0.74
        or np.abs(np.diff(stations)).max() > 0.65
    ):
        return None
    found = _frame_support(samples, nearby, trees, trajectory, extent, "boundary", station_detail=True)
    if np.any(found["distinct"]):
        return None
    visible = np.count_nonzero(found["visible"])
    shared = found["shared"]
    if visible < 0.85 * len(samples) or np.count_nonzero(shared) < 0.92 * visible:
        return None

    reference = np.asarray(longer.coords)
    if length <= 2.15:
        # One source can split into a short copy of a much longer fitted rail.
        # A complete witness must follow both nearby paths in the same frame.
        if found["full_trace"] and separation.max() <= 0.43 and longer.length >= 2.5 * length:
            return reference
        return None
    if length < 3.25 or length > 12.0:
        return None

    short_only = found["short_only"]
    long_only = found["long_only"]
    if (
        np.count_nonzero(shared >= 2) < max(5, 0.23 * visible)
        or np.count_nonzero(short_only) < 0.20 * visible
        or np.count_nonzero(long_only) < 0.15 * visible
    ):
        return None

    blend = np.where(short_only > long_only, 0.84, np.where(short_only < long_only, 0.02, 0.35))
    blend = gaussian_filter1d(
        np.where(shared > 0, blend, 0.0), 0.36 / (length / (len(samples) - 1)), mode="nearest"
    )
    start, stop = float(stations.min()), float(stations.max())
    if not 0.78 * length <= stop - start <= 1.19 * length:
        return None
    order, grid, arc, base, shift = _overlap(reference, samples, stations, start, stop, 0.18, stable=True)
    fade = np.minimum(1.0, np.minimum(grid - start, stop - grid) / 0.75)
    cap = np.minimum(1.0, 0.52 / np.maximum(np.linalg.norm(shift, axis=1), 1e-9))
    factor = np.interp(grid, stations[order], blend[order]) * fade * cap
    output = np.vstack(
        [reference[arc < start - 1e-9], base + factor[:, None] * shift, reference[arc > stop + 1e-9]]
    )
    shape = LineString(output)
    before = curve_defects(arc_samples(reference)[0], False)
    after = curve_defects(arc_samples(output)[0], False)
    if not shape.is_simple or any(a > b for a, b in zip(after, before, strict=True)):
        return None
    if _interferes(shape, neighbors):
        return None
    return output


def _passes(vote, minimum, coverage, single, dual):
    return (
        vote["covered_stations"] >= minimum
        and vote["coverage"] >= coverage
        and vote["one_share"] >= single
        and vote["two_share"] <= dual
    )


def refine(fitted, frames, trajectory, config, *, audit=None):
    """Consolidate supported copies while preserving distinct parallel tracks."""
    if not frames or not fitted:
        return fitted
    extent = np.asarray(config.dataset.patch_size[::-1]) / 2 - 0.3
    trees = weak_trees = None
    removed, updates = set(), {}
    shapes = {
        i: LineString(row["geom"][:, :2])
        for i, row in enumerate(fitted)
        if row["type"] == "vectorized" and row["cls_name"] in ("boundary", "divider")
    }
    shape_indices = list(shapes)
    shape_index = LineIndex(list(shapes.values()))

    def nearby_shapes(line, padding, ignored):
        hits = shape_index.query(line.buffer(padding), "intersects")
        return [shapes[shape_indices[k]] for k in hits if shape_indices[k] not in ignored]

    for category, width, broad_width in (("divider", 1.08, 1.26), ("boundary", 0.69, 1.43)):
        indices = [
            i
            for i, row in enumerate(fitted)
            if row["type"] == "vectorized" and row["cls_name"] == category
        ]
        if len(indices) < 2:
            continue
        roads = [shapes[i] for i in indices]
        scope = ((width, False), (broad_width, True))
        for limit, broad in scope:
            for i, j, median in _proposals(roads, limit, broad):
                shorter, longer = indices[i], indices[j]
                if shorter in removed or longer in removed or longer in updates or roads[i].length < 0.75:
                    continue
                a = arc_samples(np.asarray(roads[i].coords), 0.4)[0]
                _, b = _project(roads[j], a)
                if trees is None:
                    trees = list(_trees(frames, config.dataset.confid_thd))
                vote = _frame_support(a, b, trees, trajectory, extent, category)
                deviation = vote["center_preference_m"]
                minimum = 3 if len(frames) >= 9 else 2
                criteria = (4, 0.70, 0.82, 0.04) if broad else (minimum, 0.60, 0.72, 0.08)
                has_support = _passes(vote, *criteria)
                if (
                    not broad
                    and not has_support
                    and category == "boundary"
                    and roads[i].length > 3.25
                    and _passes(vote, 9, 0.45, 1.0, 0.0)
                ):
                    # Repeated strong votes anchor the trace. Medium-confidence
                    # samples may extend support only if they still show one strand.
                    if weak_trees is None:
                        weak_trees = list(_trees(frames, min(0.43, config.dataset.confid_thd)))
                    extra = _frame_support(a, b, weak_trees, trajectory, extent, category)
                    if (
                        _passes(extra, 12, 0.72, 1.0, 0.0)
                        and (extra["center_preference_m"] or 0.0) >= 0.10
                    ):
                        has_support = True
                        deviation = extra["center_preference_m"]
                reason = "insufficient_single_strand_support"
                path = None
                if deviation is not None and has_support:
                    strength = abs(deviation)
                    if not broad and strength < 0.05:
                        reason = "near_equal_evidence"
                    else:
                        weight = float(deviation < 0)
                        if broad and strength < 0.09:
                            weight = float(np.clip(0.5 - deviation / 0.45, 0.16, 0.84))
                        neighbors = nearby_shapes(roads[j], limit + 0.04, removed | {shorter, longer})
                        path = _safe_splice(roads[j], roads[i], weight, limit, neighbors)
                        reason = "accepted"
                if path is None and not broad and category == "boundary" and vote["two_share"] == 0:
                    neighbors = nearby_shapes(roads[j], 0.82, removed | {shorter, longer})
                    path = _partial_match(roads[i], roads[j], trees, trajectory, extent, neighbors)
                    if path is not None:
                        reason = "single_trace_with_local_support"
                if path is not None:
                    removed.add(shorter)
                    updates[longer] = path
                    shapes[longer] = LineString(path)
                if audit is not None:
                    audit.append(
                        {
                            "category": category,
                            "shorter": shorter,
                            "longer": longer,
                            "separation_m": median,
                            "length_m": roads[i].length,
                            "wide": broad,
                            "reason": reason,
                            **vote,
                        }
                    )
    return [
        {**row, "geom": updates[i]} if i in updates else row
        for i, row in enumerate(fitted)
        if i not in removed
    ]
