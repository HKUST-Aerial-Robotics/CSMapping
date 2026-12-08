"""Recover sharply turning sub-metre boundary gaps with single-detection witnesses."""

from collections import defaultdict
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree
from shapely.geometry import LineString, Point
from shapely.ops import substring

from .measure import arc_samples, curve_defects
from .tracks import endpoints, connector, resample
from .planar import LineIndex


def observation_tracks(frames, trajectory, classes, threshold):
    trace=[]
    for frame, pose in zip(frames,trajectory,strict=True):
        by_class=defaultdict(list)
        for item in frame:
            if item['cls_name'] not in classes or item.get('confidence',1.0)<=threshold or len(item['geom'])<2:
                continue
            points=np.asarray(item['geom'])[:,:2] @ pose[:2,:2].T + pose[:2,3]
            by_class[item['cls_name']].append(cKDTree(resample(points,.10)))
        trace.append((pose[:2,3],by_class))
    return trace


def witnesses(path, cls, evidence, *, tolerance=.47):
    ready=[]
    for index,(position, frame) in enumerate(evidence):
        for trace in frame[cls]:
            ds=trace.query(path)[0]
            if ds.max() <= tolerance and np.median(ds) <= tolerance*.68:
                ready.append((index,position))
                break
    return ready


def prune_close_fragments(fitted, *, max_length=.65, max_distance=.69):
    grouping=defaultdict(list)
    for k,row in enumerate(fitted):
        if row['type']=='vectorized' and row['cls_name']!='ped_crossing':
            grouping[row['cls_name']].append((k,LineString(row['geom'][:,:2])))
    remove=set()
    for records in grouping.values():
        long=[l for _,l in records if l.length>=2.5]
        if not long: continue
        index=LineIndex(long)
        for k,path in records:
            if path.length>max_length: continue
            x=np.asarray(path.coords)
            delta=(x[-1]-x[0])
            if np.linalg.norm(delta)<.18: continue
            tangent=delta/np.linalg.norm(delta)
            for idx in index.query(path.buffer(max_distance), "intersects"):
                main=long[idx]
                d=main.project(path.interpolate(.5,normalized=True))
                a=np.asarray(main.interpolate(max(0.,d-.38)).coords[0])
                b=np.asarray(main.interpolate(min(main.length,d+.38)).coords[0])
                v=b-a
                if np.linalg.norm(v)>.34 and abs(tangent@v/np.linalg.norm(v))>.85 and max(main.distance(Point(*xy)) for xy in x)<=max_distance:
                    remove.add(k); break
    return [row for k,row in enumerate(fitted) if k not in remove]


def smooth_bridge_arms(merged, left_length, bridge_length, neighbors):
    """Limit the smoothing to the two metres around one confirmed splice."""
    shape=LineString(merged)
    start=max(0.,left_length-1.55)
    end=min(shape.length,left_length+bridge_length+1.55)
    if end-start<2.: return merged
    segment=np.asarray(substring(shape,start,end).coords)
    points,length=arc_samples(segment,.12)
    if len(points)<12: return merged
    from_start=np.linspace(0,length,len(points))
    original=curve_defects(arc_samples(segment)[0],False)
    if sum(original)==0: return merged
    before=np.asarray(substring(shape,0.,start).coords)
    after=np.asarray(substring(shape,end,shape.length).coords)
    anchor=points-points[0]
    active=np.minimum(1.,np.minimum(from_start,length-from_start)/.46)[:,None]
    best=merged
    score=(sum(original),original[0])
    for bandwidth in (.44,.62,.79,1.01):
        raw=gaussian_filter1d(anchor,bandwidth/(from_start[1]-from_start[0]),axis=0,mode='nearest')-anchor
        norm=np.linalg.norm(raw,axis=1)
        for cap in (.14,.22,.32,.39):
            delta=raw*active*np.minimum(1.,cap/np.maximum(norm,1e-9))[:,None]
            corrected=points+delta
            counts=curve_defects(arc_samples(corrected)[0],False)
            if (sum(counts),counts[0])>=score: continue
            update=np.vstack([before,corrected[1:-1],after])
            candidate=LineString(update)
            if not candidate.is_simple or any(candidate.crosses(n) and not shape.crosses(n) for n in neighbors):
                continue
            score=(sum(counts),counts[0])
            best=update
            if score==(0,0): return best
    return best


def bridge_short_corners(fitted, frames, trajectory, config, *, scope=('boundary',), distance_max=1.23, tolerance=.47, minimum=3, smooth_join=True, audit=None):
    evidence=observation_tracks(frames,trajectory,scope,config.dataset.confid_thd)
    output=[]
    for name in config.dataset.cls_names:
        records=[row for row in fitted if row['cls_name']==name]
        keep={k:row for k,row in enumerate(records)}
        if name not in scope:
            output.extend(records); continue
        lines=[row['geom'][:, :2] for row in records]
        if not lines: continue
        vertices=endpoints(lines)
        raw_shapes=[LineString(xy) for xy in lines]
        shapes=LineIndex(raw_shapes)
        scored=[]
        for i,j in (sorted(cKDTree([v.point for v in vertices]).query_pairs(distance_max)) if vertices else ()):
            a,b=vertices[i],vertices[j]
            d=b.point-a.point
            gap=np.linalg.norm(d)
            if a.curve==b.curve or min(a.length,b.length)<1.4 or gap<.22: continue
            direction=d/gap
            angles=[a.tangent@direction,-b.tangent@direction,-a.tangent@b.tangent]
            if min(angles[:2])<.32 or max(angles[:2])<.66 or angles[2]<.60: continue
            crossing=connector(a,b)
            line=LineString(crossing)
            if line.length/gap>1.28 or any(k not in [a.curve,b.curve] for k in shapes.query(line,predicate='crosses')):
                continue
            arm_a=a.point-.26*a.tangent
            arm_b=b.point-.26*b.tangent
            check=np.vstack([arm_a,crossing,arm_b])
            observed=witnesses(check,name,evidence,tolerance=tolerance)
            if len(observed)<minimum: continue
            viewpoint=np.stack([pt for _,pt in observed])
            if np.max(np.linalg.norm(viewpoint-viewpoint[0],axis=1))<.8: continue
            left=lines[a.curve] if a.side else lines[a.curve][::-1]
            right=lines[b.curve][::-1] if b.side else lines[b.curve]
            merged=np.vstack([left,crossing[1:-1],right])

            if not LineString(merged).is_simple: continue
            if smooth_join:
                neighbors=[raw_shapes[k] for k in shapes.query(LineString(crossing).buffer(.54)) if k not in (a.curve,b.curve)]
                merged=smooth_bridge_arms(merged,LineString(left).length,line.length,neighbors)
            scored.append((len(observed)+sum(angles)-.8*gap,a.curve,b.curve,merged,gap,[k for k,_ in observed]))
        used=set()
        for _,a,b,xy,gap,observed in sorted(scored,key=lambda r:(-r[0],r[1],r[2])):
            if a in used or b in used: continue
            keep[a]={**keep[a],'geom':xy}
            keep.pop(b)
            used.update((a,b))
            if audit is not None:
                audit.append({'class':name,'gap_m':gap,'frames':observed})
        output.extend(keep.values())
    return output

