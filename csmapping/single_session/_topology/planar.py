"""Local non-crossing routing on geometrically noded fitted linework."""
from collections import defaultdict
from functools import lru_cache

import numpy as np
from shapely.geometry import LineString
from shapely.ops import unary_union
from shapely.strtree import STRtree


class LineIndex:
    """Index line relations on both supported Shapely major versions."""

    def __init__(self, lines):
        self.lines = lines
        self.tree = STRtree(lines)
        self.legacy_ids = None

    def query(self, line, predicate=None):
        try:
            return self.tree.query(line) if predicate is None else self.tree.query(line, predicate=predicate)
        except TypeError:
            if self.legacy_ids is None:
                self.legacy_ids = {id(geom): index for index, geom in enumerate(self.lines)}
            return [self.legacy_ids[id(geom)] for geom in self.tree.query(line)
                    if predicate is None or getattr(line, predicate)(geom)]

    def pairs(self, predicate):
        if not self.lines:
            return []
        try:
            return self.tree.query(self.lines, predicate=predicate).T
        except TypeError:
            return [(index, hit) for index, line in enumerate(self.lines)
                    for hit in self.query(line, predicate)]


EPS = 1e-7


def _parts(geom):
    if geom.geom_type == 'LineString':
        if geom.length > EPS:
            yield np.asarray(geom.coords)
    else:
        for child in geom.geoms:
            yield from _parts(child)


def _arclength(xy):
    return np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]


def _at(xy, arc, x):
    return np.array([np.interp(x, arc, xy[:, j]) for j in range(2)])


def _cut(xy, arc, lower, upper):
    interior = xy[(arc > lower + EPS) & (arc < upper - EPS)]
    return np.vstack((_at(xy, arc, lower), interior, _at(xy, arc, upper)))


def _angle_matching(ids, tangents):
    """Pair cyclically ordered half edges using a non-interleaving matching."""
    if len(ids) == 3:
        # At a T/Y junction, keep the pair best supported by straight continuation.
        return [min(((i, j) for n, i in enumerate(ids) for j in ids[n+1:]),
                    key=lambda pair: tangents[pair[0]] @ tangents[pair[1]])]

    @lru_cache(maxsize=None)
    def even(vertices):
        if not vertices:
            return 0., ()
        a = vertices[0]
        best = (float('inf'), ())
        for k in range(1, len(vertices), 2):
            b = vertices[k]
            left, left_pairs = even(vertices[1:k])
            right, right_pairs = even(vertices[k+1:])
            cost = left + right + 1. + float(tangents[a] @ tangents[b])
            if cost < best[0]:
                best = (cost, ((a, b),) + left_pairs + right_pairs)
        return best

    if len(ids) % 2 == 0:
        return even(tuple(ids))[1]
    return min((even(tuple(ids[:k] + ids[k+1:])) for k in range(len(ids))), key=lambda item: item[0])[1]


def _curve(a, b, node, trim_a, trim_b, tangent_a, tangent_b, clearance=0.):
    if trim_a + trim_b < EPS:
        return np.vstack((a, b))
    # The controls lie in the spokes' wedge unless the local tangent points outside it.
    # Blending along the radial directions keeps the two sectors separate at an X.
    p = a + 0.56 * (node - a)
    q = b + 0.56 * (node - b)
    t = np.linspace(0., 1., max(5, int(np.ceil((trim_a + trim_b) / .095)) + 1))[:, None]
    center = (1.-t)**3*a + 3.*(1.-t)**2*t*p + 3.*(1.-t)*t**2*q + t**3*b
    if clearance and min(trim_a, trim_b)>.52:
        bisector = tangent_a + tangent_b
        norm = np.linalg.norm(bisector)
        if norm > EPS:
            offset = min(clearance, .24*min(trim_a,trim_b))
            center += offset * np.sin(np.pi*t)**2 * bisector / norm
    return center


def route(paths, radius, clearance=0.):
    noded = unary_union([LineString(path) for path in paths if len(path) > 1])
    atoms = list(_parts(noded))
    if not atoms:
        return paths
    arcs = [_arclength(path) for path in atoms]
    incident = defaultdict(list)
    tangent, trim = {}, {}
    for key, (xy, arc) in enumerate(zip(atoms, arcs, strict=True)):
        for side in (0, 1):
            endpoint = (key, side)
            path = xy[::-1] if side else xy
            distance = arcs[key][-1]
            sample = _at(path, _arclength(path), min(distance, .45)) - path[0]
            norm = np.linalg.norm(sample)
            if norm < EPS:
                sample = path[1] - path[0]
                norm = np.linalg.norm(sample)
            if norm < EPS:
                continue
            tangent[endpoint] = sample / norm
            incident[tuple(path[0])].append(endpoint)
    next_edge, node_of = {}, {}
    for key, ends in incident.items():
        if len(ends) < 2:
            continue
        ends.sort(key=lambda end: np.arctan2(*tangent[end][::-1]))
        for a, b in _angle_matching(ends, tangent):
            next_edge[a], next_edge[b] = b, a
            node_of[a] = node_of[b] = np.array(key)
            if len(ends) >= 4:
                trim[a] = min(radius, .34 * arcs[a[0]][-1])
                trim[b] = min(radius, .34 * arcs[b[0]][-1])
    if not next_edge and len(atoms) == len(paths):
        return paths
    clipped = [_cut(xy, arc, trim.get((i, 0), 0.), arc[-1] - trim.get((i, 1), 0.))
               for i, (xy, arc) in enumerate(zip(atoms, arcs, strict=True))]
    result = []
    used = set()
    starts = [(i, side) for i in range(len(atoms)) for side in (0, 1) if (i, side) not in next_edge]
    starts.extend((i, 0) for i in range(len(atoms)))
    for start in starts:
        if start[0] in used:
            continue
        position, pieces = start, []
        while True:
            key, side = position
            used.add(key)
            path = clipped[key][::-1] if side else clipped[key]
            pieces.append(path)
            end = (key, 1 - side)
            if end not in next_edge:
                break
            position = next_edge[end]
            nxt, nxt_side = position
            next_point = clipped[nxt][-1 if nxt_side else 0]
            if trim.get(end, 0.) + trim.get(position, 0.) > EPS:
                bridge = _curve(path[-1], next_point, node_of[end], trim.get(end, 0.), trim.get(position, 0.),
                                tangent[end], tangent[position], clearance)
                pieces.append(bridge[1:-1])
            if nxt in used:
                pieces.append(next_point[None, :])
                break
        joined = np.concatenate(pieces)
        keep = np.r_[True, np.linalg.norm(np.diff(joined, axis=0), axis=1) > EPS]
        joined = joined[keep]
        if len(joined) > 1:
            result.append(joined)
    return result


def _erase_micro_loops(xy, cap=.82):
    """Excise loops shorter than the width of a typical corrupt local fold."""
    for _ in range(6):
        if len(xy)<3 or LineString(xy).is_simple:
            return xy
        coords = np.stack((xy[:-1], xy[1:]), axis=1)
        edges = [LineString(pair) for pair in coords]
        arcs = _arclength(xy)
        tree = LineIndex(edges)
        options = []
        for i,j in tree.pairs('intersects'):
            if j-i<=1 or (i==0 and j==len(edges)-1 and np.linalg.norm(xy[0]-xy[-1])<=EPS):
                continue
            if arcs[j]-arcs[i+1]>cap:
                continue
            cross = edges[i].intersection(edges[j])
            if cross.geom_type != 'Point':
                continue
            center=np.asarray(cross.coords[0])
            length=arcs[j]-arcs[i+1]+np.linalg.norm(xy[i+1]-center)+np.linalg.norm(xy[j]-center)
            if length<=cap:
                options.append((length,i,j,center))
        if not options:
            return xy
        _,i,j,center=min(options,key=lambda val: val[0])
        xy = np.vstack((xy[:i+1], center[None,:], xy[j+1:]))
        xy = xy[np.r_[True, np.linalg.norm(np.diff(xy,axis=0),axis=1)>EPS]]
    return xy


def certify_planar(paths):
    """Return paths with simple features and no proper within-class X junctions."""

    def valid(geoms):
        return all(line.is_simple for line in geoms) and len(LineIndex(geoms).pairs('crosses'))==0

    geoms=[LineString(xy) for xy in paths]
    if valid(geoms):
        return paths
    repaired=[]
    for xy, line in zip(paths, geoms, strict=True):
        if line.is_simple:
            repaired.append(xy)
            continue
        candidate=_erase_micro_loops(xy)
        if len(candidate)<2:
            continue
        if LineString(candidate).is_simple:
            repaired.append(candidate)
            continue
        corrected=route([candidate],.12)
        pieces=[LineString(part) for part in corrected]
        if not valid(pieces):
            corrected=list(_parts(unary_union([LineString(candidate)])))
        repaired.extend(corrected)
    geoms=[LineString(xy) for xy in repaired]
    if valid(geoms):
        return repaired
    # Noded atomic arcs preserve the stroke union. Reserve this fall-back for a
    # degenerate arrangement where re-pairing itself creates another collision.
    atoms=list(_parts(unary_union(geoms)))
    simple=[]
    for xy in atoms:
        if LineString(xy).is_simple:
            simple.append(xy)
        else:
            simple.extend(np.stack((xy[:-1],xy[1:]),axis=1))
    return simple
