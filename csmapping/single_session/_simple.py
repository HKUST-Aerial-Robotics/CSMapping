"""Tail of the ``simple`` single-session mode, applied after the generic refinement.

1. CDTW recovery: each refined curve is matched back to the raw observations of its association
   cluster; CDTW gives arc-length correspondences, and a smooth normal correction moves the curve
   towards offsets on which at least three frames agree. A change is kept only if it adds no
   reversal or zigzag and no new crossing.
2. Fold merge: a divider or road edge that runs out and back along itself (two arms closer than
   1.6 m) becomes one line, placed at the distance-weighted median of the raw detections between
   the arms. Arms that two frames see as separate tracks stay a double line.
3. Divider and road-edge curves shorter than 2 m are dropped.

The recovery gain is 0.34. See docs/reproduction.md for the scores of both modes.
"""

from collections import Counter, defaultdict

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree
from shapely import LineString, STRtree, distance, line_locate_point, points

from ..mapping._cdtw import LengthMatchCDTW
from ..mapping._geometry import interp_poly_r
from ..mapping.labels import Label2Name
from ._topology.measure import curve_defects

OPEN = ("divider", "boundary")
STEP = 0.10
MIN_LENGTH = 2.0


# ----------------------------------------------------------------------------- provenance

def observation_sources(frontend, association):
    """Per class, the (frame indices, truncated observations) of every association cluster."""
    by_geometry = defaultdict(list)
    for frame_index, frame in enumerate(frontend.frames):
        pose = frame["ego2world"]
        for label, _, element in frame["local_map"].iter_elements():
            geometry = element.transform(pose).points
            by_geometry[(Label2Name[label], geometry.shape, geometry.tobytes())].append(frame_index)
    sources = defaultdict(list)
    grid = frontend.sem_grid_map
    for name, groups in association.items():
        for cluster in groups["clusters"].values():
            if not cluster["truncated_polylines"]:
                continue
            native = iter(cluster["truncated_polylines"])
            frames = []
            cells = set(cluster["grids"])
            matched = Counter()
            for geometry in cluster["original_polylines"]:
                key = (name, geometry.shape, geometry.tobytes())
                frame = by_geometry[key][matched[key]]
                matched[key] += 1
                interpolated = interp_poly_r(geometry, grid.grid_size)
                shared = [g for g in grid.grid_type.world2grid_batch(interpolated, grid.grid_size) if g in cells]
                for part in frontend.continuous_truncator(interpolated, shared):
                    if not np.array_equal(part, next(native)):
                        raise ValueError("Association replay differs from the recorded truncation")
                    frames.append(frame)
            if next(native, None) is not None:
                raise ValueError("Association lost an observation provenance")
            sources[name].append((frames, cluster["truncated_polylines"]))
    return sources


def _sample(curve, step):
    curve = np.asarray(curve, dtype=float)[:, :2]
    arc = _stations(curve)
    keep = np.r_[True, np.diff(arc) > 1e-8]
    arc, curve = arc[keep], curve[keep]
    query = np.linspace(0., arc[-1], int(np.ceil(arc[-1] / step)) + 1)
    return query, np.column_stack([np.interp(query, arc, part) for part in curve.T])


def _counterparts(refined, paper, sources):
    """Pair refined curves with the unique paper curve (and its observations) they came from."""
    indices = defaultdict(list)
    for index, row in enumerate(paper):
        indices[row["cls_name"]].append(index)
    source_by_index = {}
    for name, group in indices.items():
        items = sources.get(name, [])
        # The fitter emits one ordered record per surviving cluster; equal counts prove the order.
        if len(items) == len(group):
            source_by_index.update(zip(group, items, strict=True))
    shapes = [LineString(row["geom"]) for row in paper]
    tree = STRtree(shapes)
    for target, row in enumerate(refined):
        base = LineString(row["geom"])
        query = _sample(row["geom"], .32)[1]
        possible = []
        for index in tree.query(base.buffer(.35), predicate="intersects"):
            if index not in source_by_index or row["cls_name"] != paper[index]["cls_name"]:
                continue
            other = shapes[index]
            if base.is_ring != other.is_ring or min(base.length, other.length) < .86 * max(base.length, other.length):
                continue
            left = distance(points(query), other)
            right = distance(points(_sample(paper[index]["geom"], .32)[1]), base)
            if min((left <= .26).mean(), (right <= .26).mean()) >= .88:
                possible.append(index)
        if len(possible) == 1:
            frames, observations = source_by_index[possible[0]]
            yield target, frames, observations


# ----------------------------------------------------------------------------- CDTW recovery

def _stations(curve):
    return np.r_[0., np.cumsum(np.linalg.norm(np.diff(curve, axis=0), axis=1))]


def _tangent(curve, cyclic=False):
    if cyclic:
        inner = curve[:-1]
        direction = np.roll(inner, -2, axis=0) - np.roll(inner, 2, axis=0)
        direction = np.concatenate([direction, direction[:1]])
    else:
        index = np.arange(len(curve))
        direction = curve[np.minimum(index + 2, len(curve) - 1)] - curve[np.maximum(index - 2, 0)]
    return direction / np.maximum(np.linalg.norm(direction, axis=1, keepdims=True), 1e-8)


def _median_columns(values):
    columns = np.isfinite(values).any(axis=0)
    output = np.full(values.shape[1], np.nan)
    output[columns] = np.nanmedian(values[:, columns], axis=0)
    return output


def _offsets(query, guide, directions, trace, parameter, radius):
    """Signed normal offsets where the guide normals cross one observation."""
    if parameter is None or len(parameter) != len(trace):
        return None
    valid = np.isfinite(parameter)
    if valid.sum() < 2:
        return None
    lo, hi = np.minimum(parameter[:-1], parameter[1:]), np.maximum(parameter[:-1], parameter[1:])
    vector = np.diff(trace, axis=0)
    length = np.linalg.norm(vector, axis=1)
    near = ((query[:, None] >= lo - .44) & (query[:, None] <= hi + .44) & (hi - lo < .94)
            & valid[:-1] & valid[1:])
    i, j = np.nonzero(near)
    if not len(i):
        return None
    along = (vector[j] * directions[i]).sum(axis=1)
    accept = np.abs(along) > .66 * length[j]
    fraction = np.divide(((guide[i] - trace[j]) * directions[i]).sum(axis=1), along,
                         out=np.full_like(along, np.inf), where=accept)
    valid = (fraction >= -1e-7) & (fraction <= 1. + 1e-7)
    i, j, fraction = i[valid], j[valid], fraction[valid]
    delta = trace[j] + fraction[:, None] * vector[j] - guide[i]
    normal = directions[:, [1, 0]] * [-1, 1]
    offset = (delta * normal[i]).sum(axis=1)
    plausible = np.abs(offset) <= radius
    out = np.full(len(query), np.nan)
    for row in np.unique(i[plausible]):
        matches = offset[(i == row) & plausible]
        if np.ptp(matches) <= .22:
            out[row] = np.median(matches)
    return out


def _second_difference(n, cyclic):
    centre = np.arange(n) if cyclic else np.arange(1, n - 1)
    columns = ((centre[:, None] + [-1, 0, 1]) % n).ravel()
    rows = np.repeat(np.arange(len(centre)), 3)
    return coo_matrix((np.tile([1., -2., 1.], len(centre)), (rows, columns)), shape=(len(centre), n)).tocsc()


def recover_curve(guide, observations, frame_ids, *, step=.30, radius=.78, min_votes=3, cap=.29,
                  gain=.34, stiffness=2.2, maximum_mad=.22):
    """Move a curve towards normal offsets on which at least ``min_votes`` frames agree."""
    guide = np.ascontiguousarray(np.asarray(guide)[:, :2], dtype=float)
    if len(guide) < 2 or len(observations) < min_votes:
        return None
    path = LineString(guide)
    if path.length < 1.5 or not path.is_simple:
        return None
    closed = path.is_ring
    query, reference = _sample(guide, step)
    directions = _tangent(reference, closed)
    if not np.any(directions):
        return None
    matcher = LengthMatchCDTW(reference, res=.4)
    arc = _stations(reference)
    observed = defaultdict(list)
    for frame, trace in zip(frame_ids, observations, strict=True):
        trace = np.asarray(trace, dtype=float)[:, :2]
        if len(trace) < 2 or not np.isfinite(trace).all() or _stations(trace)[-1] < .8:
            continue
        _, trace = _sample(trace, .33)
        try:
            parameter = matcher.compute_parameters(trace)
        except (IndexError, ValueError, RuntimeError):
            continue
        offset = _offsets(arc, reference, directions, trace, parameter, radius)
        if offset is not None and np.isfinite(offset).any():
            observed[frame].append(offset)
    if len(observed) < min_votes:
        return None
    votes = np.stack([_median_columns(np.stack(rows)) for rows in observed.values()])
    support = np.isfinite(votes).sum(axis=0)
    median = _median_columns(votes)
    mad = _median_columns(np.abs(votes - median))
    agreed = (support >= min_votes) & (mad < maximum_mad)
    if agreed.sum() < 4:
        return None
    count = len(reference) - int(closed)
    weights = np.where(agreed, 1., 12.)[:count]
    if not closed:
        end = np.minimum(query, query[-1] - query)
        weights[end < .61] = 22.
    normal = directions[:, [1, 0]] * [-1, 1]
    delta = np.where(agreed, np.clip(median, -cap, cap), 0.) * gain
    targets = reference + delta[:, None] * normal
    if not closed:
        targets[end < .61] = reference[end < .61]
    second = _second_difference(count, closed)
    proposal = spsolve(diags(weights, format="csc") + stiffness * (second.T @ second), targets[:count] * weights[:, None])
    if closed:
        proposal = np.concatenate([proposal, proposal[:1]])
    movement = proposal - reference
    norm = np.linalg.norm(movement, axis=1)
    taper = np.clip(gaussian_filter1d(agreed.astype(float), 1.05) * 1.55, 0., 1.)
    if not closed:
        taper *= np.minimum(end / .9, 1.)
    proposal = reference + movement * (taper * np.minimum(1., cap / np.maximum(norm, 1e-9)))[:, None]
    if closed:
        proposal[-1] = proposal[0]
    revised = LineString(proposal)
    if not revised.is_simple or path.length * .93 > revised.length or path.length * 1.05 < revised.length:
        return None
    if np.linalg.norm(proposal - reference, axis=1).max() < .015:
        return None
    return proposal


def _reject_new_crossings(base, curves):
    geometries = [LineString(row["geom"]) for row in base]
    tree = STRtree(geometries)
    curves = list(curves)
    for i, (old, candidate) in enumerate(zip(base, curves, strict=True)):
        if old is candidate:
            continue
        revised = LineString(candidate["geom"])
        possible = tree.query(revised.buffer(.35), predicate="intersects")
        if any(i != j and revised.crosses(geometries[j]) and not geometries[i].crosses(LineString(base[j]["geom"]))
               for j in possible):
            curves[i] = old
        else:
            geometries[i] = revised
    return curves


def recover_map(refined, paper, sources):
    out = list(refined)
    for index, frames, observations in _counterparts(refined, paper, sources):
        before = refined[index]["geom"]
        closed = LineString(before).is_ring
        defects = curve_defects(_sample(before, .2)[1], closed)
        curve = recover_curve(before, observations, frames)
        if curve is not None and all(
                a <= b for a, b in zip(curve_defects(_sample(curve, .2)[1], closed), defects, strict=True)):
            out[index] = {**refined[index], "geom": curve}
    return _reject_new_crossings(refined, out)


# ----------------------------------------------------------------------------- fold merge

def _length(g):
    return float(np.linalg.norm(np.diff(g, axis=0), axis=1).sum()) if len(g) > 1 else 0.0


def _resample(g, step=STEP):
    d = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(g, axis=0), axis=1))]
    if d[-1] < 1e-9:
        return g[:1].copy()
    s = np.linspace(0.0, d[-1], max(2, int(np.ceil(d[-1] / step)) + 1))
    return np.column_stack([np.interp(s, d, g[:, k]) for k in range(2)])


class _Detections:
    """Raw detections above the admission threshold, as world points per class."""

    def __init__(self, frames, trajectory, config):
        points, frame_ids, ego = defaultdict(list), defaultdict(list), defaultdict(list)
        for k, (frame, pose) in enumerate(zip(frames, trajectory, strict=True)):
            for row in frame:
                if row.get("confidence", 1.0) < config.dataset.confid_thd:
                    continue
                local = np.asarray(row["geom"], dtype=np.float64)[:, :2]
                if len(local) < 2:
                    continue
                world = _resample(local @ pose[:2, :2].T + pose[:2, 3])
                points[row["cls_name"]].append(world)
                frame_ids[row["cls_name"]].append(np.full(len(world), k))
                ego[row["cls_name"]].append(np.linalg.norm(world - pose[:2, 3], axis=1))
        self.points = {c: np.concatenate(v) for c, v in points.items()}
        self.frames = {c: np.concatenate(v) for c, v in frame_ids.items()}
        self.ego = {c: np.concatenate(v) for c, v in ego.items()}
        self.trees = {c: cKDTree(v) for c, v in self.points.items()}


def _arms(g, closed):
    """Candidate (arm A, arm B) pairs that both start at a fold tip."""
    if closed:
        ring = g[:-1] if np.linalg.norm(g[0] - g[-1]) < 1e-9 else g
        n = len(ring)
        if n < 6:
            return []
        k = max(1, n // 400)
        coarse = np.arange(0, n, k)
        dist = np.linalg.norm(ring[coarse, None] - ring[None, coarse], axis=-1)
        i, j = np.unravel_index(np.argmax(dist), dist.shape)
        i, j = sorted((int(coarse[i]), int(coarse[j])))
        return [(ring[i:j + 1], np.concatenate([ring[j:], ring[:i + 1]])[::-1])]
    out = []
    for anchor in (g[0], g[-1]):
        t = int(np.argmax(np.linalg.norm(g - anchor, axis=1)))
        if 3 <= t <= len(g) - 4:
            out.append((g[t::-1], g[t:]))
    return out


def _running_median(values, half):
    if half < 1 or len(values) < 3:
        return values
    padded = np.pad(values, half, mode="edge")
    return np.array([np.median(padded[i:i + 2 * half + 1]) for i in range(len(values))])


def _placement(a, b, label, detections, scale=5.0):
    """Position t in [0, 1] from arm a to arm b at each station, or None for a real double line."""
    tree = detections.trees.get(label)
    sep = np.linalg.norm(b - a, axis=1)
    t = np.full(len(a), 0.5)
    if tree is None:
        return t
    pts, frames = detections.points[label], detections.frames[label]
    weights = np.exp(-detections.ego[label] / scale)
    both = {}
    for i in range(len(a)):
        if sep[i] < 1e-6:
            continue
        near = tree.query_ball_point(0.5 * (a[i] + b[i]), sep[i] / 2 + 0.3)
        if len(near) < 5:
            continue
        axis = (b[i] - a[i]) / sep[i]
        frac = np.clip(((pts[near] - a[i]) @ axis) / sep[i], -0.25, 1.25)
        order = np.argsort(frac)
        cumulative = np.cumsum(weights[near][order])
        t[i] = float(np.clip(frac[order][np.searchsorted(cumulative, 0.5 * cumulative[-1])], 0.0, 1.0))
        if sep[i] >= 0.6:
            for k in np.unique(frames[near]):
                f = frac[frames[near] == k]
                if (f < 0.25).mean() >= 0.3 and (f > 0.75).mean() >= 0.3:
                    both[int(k)] = both.get(int(k), 0) + 1
    # Separate tracks on both arms in two or more frames, over at least 1 m each.
    if sum(count >= int(1.0 / STEP) for count in both.values()) >= 2:
        return None
    return _running_median(t, int(0.5 / STEP))


def _fold(a, b, label, detections, width=1.6, mean_width=1.2, cover=0.85, minimum=2.0):
    short, long_ = (a, b) if _length(a) <= _length(b) else (b, a)
    dist, index = cKDTree(long_).query(short)
    inside = dist <= width
    span = len(inside) if inside.all() else int(np.argmin(inside))
    if span < 2:
        return None
    matched = _length(short[:span])
    if matched < minimum or matched < cover * _length(short) or dist[:span].mean() > mean_width:
        return None
    partner = index[:span]
    if np.any(np.diff(partner) < -3):
        return None
    first, second = short[:span], long_[partner]
    t = _placement(first, second, label, detections)
    if t is None:
        return None
    middle = first + t[:, None] * (second - first)
    tail = long_[partner[-1] + 1:]
    merged = np.concatenate([middle, tail]) if len(tail) else middle
    merged = merged[np.r_[True, np.linalg.norm(np.diff(merged, axis=0), axis=1) > 1e-6]]
    return _resample(merged) if len(merged) >= 2 else None


def merge_folds(curves, frames, trajectory, config):
    detections = _Detections(frames, trajectory, config)
    out = []
    for row in curves:
        if row["cls_name"] in OPEN:
            g = _resample(np.asarray(row["geom"], dtype=np.float64)[:, :2])
            if len(g) >= 8 and _length(g) >= 4.0:
                closed = np.linalg.norm(g[0] - g[-1]) < 0.5
                best = None
                for a, b in _arms(g, closed):
                    merged = _fold(a, b, row["cls_name"], detections)
                    if merged is not None and (best is None or _length(merged) < _length(best)):
                        best = merged
                if best is not None and LineString(best).is_simple:
                    row = {**row, "geom": best}
        out.append(row)
    return out


def drop_short(curves, minimum=MIN_LENGTH):
    return [row for row in curves
            if not (row["cls_name"] in OPEN and _length(np.asarray(row["geom"], dtype=float)[:, :2]) < minimum)]


def refine_simple_map(paper, refined, frontend, association, frames, trajectory, config):
    """paper: native fit; refined: its generic refinement; returns the simple-mode map."""
    recovered = recover_map(refined, paper, observation_sources(frontend, association))
    return drop_short(merge_folds(recovered, frames, trajectory, config))
