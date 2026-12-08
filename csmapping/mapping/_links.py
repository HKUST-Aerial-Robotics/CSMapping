"""Optional front-end rules of the ``simple`` single-session mode.

Both rules are off by default, so the paper configuration is unchanged.

* End-to-end linking joins divider and road-edge clusters whose cells come within a few grid
  cells and whose gap continues both pieces along their local direction. Parallel lines and
  crosswalks keep the paper's 8-neighbour clusters.
* Gap bridging lets the continuous truncator keep an observation across a short run of samples
  outside its cluster.
"""

import numpy as np
from scipy.spatial import cKDTree

AXIS_RADIUS = 8      # cells used to estimate a piece's local direction
MAX_ANGLE_DEG = 35.0  # largest angle between the gap and that direction
END_SLACK = 1.0      # cells a piece may extend past the gap start and still count as an end


def _local_axis(cells, at):
    near = cells[np.max(np.abs(cells - at), axis=1) <= AXIS_RADIUS]
    if len(near) < 3:
        return None, near
    _, _, vt = np.linalg.svd(near - near.mean(axis=0), full_matrices=False)
    return vt[0], near


def _continues(cells, start, stop):
    """True if the gap start->stop leaves the piece at one of its ends along its local direction."""
    axis, near = _local_axis(cells, start)
    if axis is None:
        return True
    bridge = (stop - start).astype(float)
    length = np.linalg.norm(bridge)
    if length == 0:
        return True
    if np.max((near - start) @ (bridge / length)) > END_SLACK:
        return False
    return abs(axis @ bridge) / length >= np.cos(np.deg2rad(MAX_ANGLE_DEG))


def link_line_clusters(clusters, gap, classes):
    """Merge clusters of ``classes`` across gaps of at most ``gap`` cells (Chebyshev)."""
    for name in classes:
        if name not in clusters or len(clusters[name]) < 2:
            continue
        ids = list(clusters[name])
        cells = {i: np.array(sorted(clusters[name][i])) for i in ids}
        trees = {i: cKDTree(cells[i]) for i in ids}
        parent = {i: i for i in ids}

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for n, i in enumerate(ids):
            for j in ids[n + 1:]:
                distance, index = trees[j].query(cells[i], distance_upper_bound=gap * 1.5 + 1e-9, p=np.inf)
                close = np.isfinite(distance) & (distance <= gap)
                if not close.any():
                    continue
                k = int(np.argmin(np.where(close, distance, np.inf)))
                a, b = cells[i][k], cells[j][index[k]]
                if _continues(cells[i], a, b) and _continues(cells[j], b, a):
                    parent[find(i)] = find(j)
        merged = {}
        for i in ids:
            merged.setdefault(find(i), set()).update(clusters[name][i])
        clusters[name] = {n: group for n, group in enumerate(merged.values(), 1)}
    return clusters


def bridge_mask(mask, gap):
    """Fill interior runs of at most ``gap`` False samples between True samples."""
    mask = np.array(mask, dtype=bool)
    index = np.flatnonzero(mask)
    for a, b in zip(index[:-1], index[1:]):
        if 1 < b - a <= gap + 1:
            mask[a:b] = True
    return mask


def mean_width(ring):
    """2 * area / perimeter of a closed polyline: about half the width of a thin loop."""
    g = np.asarray(ring, dtype=float)[:, :2]
    if len(g) < 3:
        return 0.0
    perimeter = np.linalg.norm(np.diff(np.r_[g, g[:1]], axis=0), axis=1).sum()
    x, y = g[:, 0], g[:, 1]
    area = 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
    return 2 * area / max(perimeter, 1e-9)
