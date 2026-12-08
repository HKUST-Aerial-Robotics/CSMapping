"""Remove unsupported terminal traversals that repeat the same curve backwards."""

from collections import defaultdict

import numpy as np
from shapely.geometry import LineString
from shapely.ops import substring

from ._topology.measure import arc_samples, turn_stations
from ._topology.parallel import _frame_support, _project, _safe_splice, _trees


def _candidates(path, uncertainty):
    if path.is_closed or np.linalg.norm(np.asarray(path.coords[0]) - path.coords[-1]) < 0.20:
        return
    for cut, _ in turn_stations(np.asarray(path.coords), 90.0):
        length = path.length - cut
        if length < 2 * uncertainty or cut < 0.90 * length:
            continue
        preceding = substring(path, max(0.0, cut - length - 2 * uncertainty), cut)
        tail = substring(path, cut, path.length)
        sampled, _ = arc_samples(np.asarray(tail.coords), 0.16)
        stations, nearest = _project(preceding, sampled)
        separation = np.linalg.norm(sampled - nearest, axis=1)
        if (
            np.quantile(separation, 0.90) <= 1.5 * uncertainty
            and np.median(separation) <= uncertainty
            and stations[0] - stations[-1] >= 0.82 * length
            and np.mean(np.diff(stations) <= 0.04) >= 0.91
        ):
            yield cut, tail


def _traces(frames, trajectory, confidence):
    by_label = defaultdict(list)
    for frame_id, (frame, pose) in enumerate(zip(frames, trajectory, strict=True)):
        for row in frame:
            xy = np.asarray(row["geom"])[:, :2]
            if len(xy) < 2 or row.get("confidence", 1.0) < confidence:
                continue
            by_label[row["cls_name"]].append((frame_id, LineString(xy @ pose[:2, :2].T + pose[:2, 3])))
    return by_label


def _witnesses(path, traces, tolerance):
    query, _ = arc_samples(path.coords, 0.16)
    frames = set()
    for index, trace in traces:
        if index in frames or trace.length < 0.72 * path.length or trace.distance(path) > tolerance:
            continue
        matched, nearest = _project(trace, query)
        ds = np.linalg.norm(query - nearest, axis=1)
        if np.mean(ds <= tolerance) < 0.92 or max(ds[0], ds[-1]) > tolerance:
            continue
        advance = matched[-1] - matched[0]
        if (
            abs(advance) >= 0.72 * path.length
            and np.mean(np.diff(matched) * np.sign(advance) >= -0.10) >= 0.93
        ):
            frames.add(index)
    return frames


def refine(fitted, *, scene, trajectory, config, uncertainty=0.65, tolerance=0.46, receipt=None):
    """Trim only where a witnessed approach leads to an unsupported retrace."""
    reference = {
        i: LineString(np.asarray(row["geom"])[:, :2])
        for i, row in enumerate(fitted)
        if row["type"] == "vectorized" and len(row["geom"]) >= 2
    }
    result = list(fitted)
    evidence = axis_trees = None
    half = np.asarray(config.dataset.patch_size)[::-1] / 2
    for index, source in reference.items():
        row = fitted[index]
        for reversed_path in (False, True):
            path = LineString(np.asarray(source.coords)[::-1]) if reversed_path else source
            for cut, tail in _candidates(path, uncertainty):
                # Keep the edit local to one observation footprint.
                if tail.length > 2 * min(half):
                    continue
                # Preserve crossings with any other curve regardless of its label.
                if any(tail.crosses(other) for j, other in reference.items() if j != index):
                    continue
                radius = min(2.4, tail.length)
                query = substring(path, cut - radius, cut + radius)
                samples, _ = arc_samples(np.asarray(query.coords), 0.24)
                visible = sum(
                    np.mean(np.all(np.abs((samples - p[:2, 3]) @ p[:2, :2]) <= half, axis=1)) >= 0.9
                    for p in trajectory
                )
                if visible < 3:
                    continue
                if evidence is None:
                    evidence = _traces(scene["frames"], trajectory, config.dataset.confid_thd)
                traces = evidence[row["cls_name"]]
                approach = substring(path, cut - radius * 1.5, cut - 0.3)
                full_turn = _witnesses(query, traces, tolerance)
                incoming = _witnesses(approach, traces, tolerance)
                if len(full_turn) >= 2 or len(incoming) < 2:
                    continue
                if axis_trees is None:
                    axis_trees = list(_trees(scene["frames"], config.dataset.confid_thd))
                kept = substring(path, 0.0, cut)
                aa, _ = arc_samples(np.asarray(tail.coords), 0.29)
                _, bb = _project(kept, aa)
                votes = _frame_support(aa, bb, axis_trees, trajectory, half - 0.3, row["cls_name"])
                preference = votes["center_preference_m"]
                if (
                    votes["coverage"] < 0.80
                    or votes["one_share"] < 0.9
                    or votes["two_share"] > 0.05
                    or preference is None
                    or abs(preference) < config.grid_mapping.size / 2
                ):
                    continue
                if tail.length > 0.8 * kept.length and preference < 0:
                    continue
                rest = _safe_splice(
                    kept,
                    tail,
                    0.0 if preference >= 0 else 0.8,
                    uncertainty * 1.6,
                    [other for j, other in reference.items() if j != index],
                )
                result[index] = {**row, "geom": rest[::-1] if reversed_path else rest}
                if receipt is not None:
                    receipt.append(
                        {
                            "index": index,
                            "label": row["cls_name"],
                            "reversed": reversed_path,
                            "trim_m": tail.length,
                            "tip_xy": rest[-1].tolist(),
                            "visible_frames": int(visible),
                            "incoming_frames": sorted(incoming),
                            "whole_turn_frames": sorted(full_turn),
                            **votes,
                        }
                    )
                break
            if result[index] is not row:
                break
    return result
