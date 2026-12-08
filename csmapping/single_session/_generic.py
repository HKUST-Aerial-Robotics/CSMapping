"""Refine fitted curves using shared geometry and independent observations."""

from collections import defaultdict

import numpy as np
from shapely.geometry import LineString

from ._generic_curves import prune_short_responses, refine as rebuild_curves
from ._generic_retrace import refine as trim_retraces
from ._refine_alignment import align_nearby
from ._topology.ordered_fit import apply as fit_ordered

from ._topology.measure import arc_samples
from ._topology.parallel import (
    _frame_support,
    _match,
    _project,
    _safe_splice,
    _trees,
)
from ._topology.planar import LineIndex


def _merge_traces(fitted, scene, trajectory, config, *, max_distance=1.35, receipt=None):
    by_label = defaultdict(list)
    paths = {}
    for index, row in enumerate(fitted):
        geometry = row["geom"]
        if row["type"] != "vectorized" or len(geometry) < 2 or not np.isfinite(geometry).all():
            continue
        by_label[row["cls_name"]].append(index)
        paths[index] = LineString(geometry[:, :2])
    if not paths or not scene["frames"]:
        return fitted

    indexes = list(paths)
    index = LineIndex([paths[i] for i in indexes])
    extent = np.asarray(config.dataset.patch_size[::-1]) / 2 - 0.30
    trees = None
    removed, updates = set(), {}
    for label, family in by_label.items():
        active = set()
        for i in sorted(family, key=lambda j: (-paths[j].length, j)):
            shorter = paths[i]
            nearby = index.query(shorter.buffer(max_distance), "intersects")
            neighbors = [indexes[k] for k in nearby if indexes[k] in active]
            options = []
            for j in neighbors:
                longer = paths[j]
                if shorter.equals(longer):
                    options.append((0.0, j, None, None))
                    continue
                if shorter.is_ring or longer.is_ring or not shorter.is_simple or not longer.is_simple:
                    continue
                median = _match(shorter, longer, max_distance, broad=True)
                if median is None:
                    median = _match(shorter, longer, max_distance * 0.65, broad=False)
                if median is not None:
                    options.append((median, j, shorter, longer))
            for median, j, shorter, longer in sorted(options):
                if shorter is None:
                    removed.add(i)
                    break
                if trees is None:
                    trees = list(_trees(scene["frames"], config.dataset.confid_thd))
                samples, _ = arc_samples(np.asarray(shorter.coords), 0.29)
                _, nearest = _project(longer, samples)
                votes = _frame_support(samples, nearest, trees, trajectory, extent, label)
                residual = votes["center_preference_m"]
                if (
                    residual is None
                    or votes["covered_stations"] < 4
                    or votes["coverage"] < 0.70
                    or votes["one_share"] < 0.83
                    or votes["two_share"] > 0.06
                ):
                    continue
                if votes["two_share"] > 0.02 and median > 0.65:
                    continue
                if np.any(np.linalg.norm(samples[[0, -1]] - nearest[[0, -1]], axis=1) > max_distance):
                    continue
                contenders = index.query(longer.buffer(max_distance), "intersects")
                barriers = [paths[indexes[k]] for k in contenders if indexes[k] not in removed | {i, j}]
                weight = (
                    float(residual < 0.0)
                    if abs(residual) >= 0.09
                    else float(np.clip(0.5 - residual / 0.45, 0.16, 0.84))
                )
                path = _safe_splice(longer, shorter, weight, max_distance, barriers)
                paths[j] = LineString(path)
                updates[j] = {**fitted[j], "geom": path}
                removed.add(i)
                if receipt is not None:
                    receipt.append({"kept": j, "removed": i, "median_separation_m": median, **votes})
                break
            else:
                active.add(i)
    return [updates.get(i, row) for i, row in enumerate(fitted) if i not in removed]


def _topology_safe(before, candidate):
    paths = {
        i: LineString(row["geom"][:, :2])
        for i, row in enumerate(before)
        if row["type"] == "vectorized" and len(row["geom"]) >= 2
    }
    ids = list(paths)
    tree = LineIndex(list(paths.values()))
    result = list(before)
    for i, (old, new) in enumerate(zip(before, candidate, strict=True)):
        if old is new or i not in paths:
            continue
        path = LineString(new["geom"][:, :2])
        if not path.is_simple:
            continue
        if any(
            ids[j] != i and path.crosses(paths[ids[j]]) and not paths[i].crosses(paths[ids[j]])
            for j in tree.query(path.buffer(0.23), "intersects")
        ):
            continue
        paths[i] = path
        result[i] = new
    return result


def refine_generic_map(fitted, frames, trajectory, config, *, receipt=None):
    """Apply the same rules to all curve families and leave the paper fit intact."""
    if not fitted or not frames:
        return fitted
    scene = {"frames": frames}
    context = dict(scene=scene, trajectory=trajectory, config=config)
    rebuilt = rebuild_curves(fitted, **context)
    aligned = _topology_safe(rebuilt, align_nearby(rebuilt, frames, trajectory, config))
    labels = tuple(dict.fromkeys(row["cls_name"] for row in aligned))
    cdtw_fits = []
    fitted = fit_ordered(
        aligned, **context, classes=labels, max_elements=None, max_length=float("inf"), receipt=cdtw_fits
    )
    merges, removed = [], []
    fitted = _merge_traces(fitted, scene, trajectory, config, receipt=merges)
    # Refitting and consolidating can make previously incompatible ends align.
    fitted = rebuild_curves(fitted, **context, stroke_limit=0.0, smoothing=0.0, crossings=False)
    retraces = []
    fitted = trim_retraces(fitted, **context, receipt=retraces)
    fitted = prune_short_responses(fitted, **context, audit=removed)
    if receipt is not None:
        receipt.update(
            cdtw=cdtw_fits, duplicates=merges, retraces=retraces, low_support_fragments=removed
        )
    return fitted
