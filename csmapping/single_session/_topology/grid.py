"""Validate short and divergent vector strokes against per-frame semantic grids."""

from collections import defaultdict

import cv2
import numpy as np
from scipy.ndimage import maximum_filter
from shapely.geometry import LineString, Point

from .measure import arc_samples
from .planar import LineIndex


_GRID = .20


class Evidence:
    """Each frame contributes at most one support vote per class and cell."""

    def __init__(self, fitted, frames, trajectory, classes, threshold):
        self.names = tuple(classes)
        self.grid = _GRID
        seen = []
        all_xy = []
        for frame, pose in zip(frames,trajectory,strict=True):
            items = defaultdict(list)
            for vector in frame:
                name = vector["cls_name"]
                confidence = vector.get("confidence",1.)
                if name not in self.names or confidence <= .30:
                    continue
                points = np.asarray(vector["geom"])[:,:2]
                if len(points) < 2 or not np.isfinite(points).all():
                    continue
                world = points @ pose[:2,:2].T + pose[:2,3]
                all_xy.append(world)
                items[name].append((world,confidence > threshold))
            seen.append(items)
        if not all_xy:
            all_xy = [np.array([[0.,0.]])]
        merged = np.concatenate(all_xy)
        lo = np.floor(merged.min(axis=0)/_GRID).astype(int)-3
        hi = np.ceil(merged.max(axis=0)/_GRID).astype(int)+3
        self.origin = lo
        self.shape = tuple(hi-lo+1)[::-1]
        self.strong = {name:np.zeros(self.shape,dtype=np.uint16) for name in self.names}
        self.weak = {name:np.zeros(self.shape,dtype=np.uint16) for name in self.names}
        if np.prod(self.shape) > 14_000_000:
            raise ValueError(f"Unexpected map grid extent {self.shape}")
        mask = np.zeros(self.shape,dtype=np.uint8)
        for frame in seen:
            for name, items in frame.items():
                polys = [np.rint(world/_GRID).astype(np.int32)-lo.astype(np.int32) for world,_ in items]
                accepted = [p for p, (_,strong) in zip(polys,items,strict=True) if strong]
                mask.fill(0)
                if accepted:
                    cv2.polylines(mask,accepted,False,1,1)
                    self.strong[name] += maximum_filter(mask,size=3,mode="constant")
                mask.fill(0)
                cv2.polylines(mask,polys,False,1,1)
                self.weak[name] += maximum_filter(mask,size=3,mode="constant")

    def votes(self, name, points):
        coords = np.rint(points/_GRID).astype(int)-self.origin
        x,y = coords.T
        height,width = self.shape
        inside = (x>=0)&(x<width)&(y>=0)&(y<height)
        strong = np.zeros(len(points),dtype=np.uint16)
        weak = np.zeros(len(points),dtype=np.uint16)
        strong[inside] = self.strong[name][y[inside],x[inside]]
        weak[inside] = self.weak[name][y[inside],x[inside]]
        return strong,weak


def _similar_to_longer(geometry, shapes, tree, i):
    if geometry.length > 3.5:
        return False
    samples,_ = arc_samples(np.asarray(geometry.coords),.15)
    for k in tree.query(geometry.buffer(.48), "intersects"):
        other = shapes[k]
        if k==i or other.length < max(2.4, geometry.length*1.6):
            continue
        # A near-duplicate has a closely offset trace, not merely one crossing point.
        errors = np.array([other.distance(Point(xy)) for xy in samples])
        if np.quantile(errors,.8) < .22 and np.max(errors) < .38:
            return True
    return False


def _short_outlier(row, evidence, length_limit, min_strong, min_weak, share):
    samples,length = arc_samples(row["geom"],.17)
    if not length or length > length_limit:
        return False
    strong,weak = evidence.votes(row["cls_name"],samples)
    supported = (strong>=min_strong)|(weak>=min_weak)
    return float(np.mean(supported)) < share


def refine(fitted, *, scene, trajectory, config, max_length=(1.25,2.2,2.6),
           min_strong=3, min_weak=5, share=.65, prune_duplicates=True, **_):
    """Drop short isolated responses that lack repeated raster association."""
    classes=("divider","boundary","ped_crossing")
    size=dict(zip(classes,max_length,strict=True))
    evidence = Evidence(fitted,scene["frames"],trajectory,classes,config.dataset.confid_thd)
    remove=set()
    for name in classes:
        ids = [i for i,row in enumerate(fitted) if row["cls_name"]==name
               and row["type"]=="vectorized" and len(row["geom"])>=2]
        shapes = [LineString(fitted[i]["geom"][:,:2]) for i in ids]
        if not shapes:
            continue
        tree = LineIndex(shapes)
        for j,i in enumerate(ids):
            row = fitted[i]
            if _short_outlier(row,evidence,size[name],min_strong,min_weak,share):
                remove.add(i)
            elif prune_duplicates and name != 'ped_crossing' and _similar_to_longer(shapes[j],shapes,tree,j):
                remove.add(i)
    return [row for i,row in enumerate(fitted) if i not in remove]
