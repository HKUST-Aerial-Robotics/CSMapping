"""Refit supported lane samples with order-preserving CDTW parameterization."""

from __future__ import annotations

from collections import defaultdict

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree
from shapely.geometry import LineString

from csmapping.mapping._cdtw import LengthMatchCDTW
from .measure import curve_defects
STEP = 0.24


def arc_sample(curve, step=STEP):
    distance = np.r_[0., np.cumsum(np.linalg.norm(np.diff(curve, axis=0), axis=1))]
    length = distance[-1]
    if length <= 0:
        return curve[:1]
    t = np.linspace(0., length, int(np.ceil(length / step)) + 1)
    return np.column_stack([np.interp(t, distance, dim) for dim in curve.T])


def runs(mask):
    return np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)


def tangent(points):
    i = np.arange(len(points))
    wing = min(3, max(len(i)//3, 1))
    vec = points[np.minimum(i+wing,len(i)-1)] - points[np.maximum(i-wing,0)]
    return vec / np.maximum(np.linalg.norm(vec, axis=1, keepdims=True), 1e-9)


def world_detections(scene, trajectory, classes, conf):
    frames = defaultdict(list)
    for i, (frame, pose) in enumerate(zip(scene['frames'], trajectory, strict=True)):
        for record in frame:
            name = record['cls_name']
            confidence = float(record.get('confidence', 1.0))
            if name not in classes or confidence < conf:
                continue
            geom = record['geom'][:, :2] @ pose[:2, :2].T + pose[:2, 3]
            sample = arc_sample(geom)
            if len(sample) >= 4:
                frames[name].append((i, confidence, sample))
    return frames


def segment_length(points):
    return float(np.linalg.norm(np.diff(points,axis=0),axis=1).sum())


def association(guide, observations, radius=.52):
    tree = cKDTree(guide)
    direction = tangent(guide)
    tracks = defaultdict(list)
    for frame_id, confidence, raw in observations:
        distance, index = tree.query(raw)
        aligned = np.abs((direction[index] * tangent(raw)).sum(axis=1)) >= .91
        possible = (distance < radius) & aligned
        for left,right in runs(possible):
            piece = raw[left:right]
            if len(piece) < 9 or np.ptp(index[left:right]) < 8:
                continue
            length = segment_length(piece)
            midpoint = np.mean(distance[left:right])
            score = length * confidence / (.20 + midpoint)
            tracks[frame_id].append((score, confidence, piece))
    best = [(frame, *max(rows, key=lambda row:row[0])) for frame,rows in tracks.items()]
    return sorted(best, key=lambda row:-row[1])[:7]


def align(curve, traces, gain=.52, cap=.14, min_votes=3):
    guide = arc_sample(curve, .36)
    station = np.r_[0.,np.cumsum(np.linalg.norm(np.diff(guide,axis=0),axis=1))]
    normal = tangent(guide)[:,[1,0]] * [1,-1]
    matcher = LengthMatchCDTW(guide, res=.40)
    residuals, frames = [], []
    for frame, _, conf, points in traces:
        raw = np.ascontiguousarray(arc_sample(points,.34),dtype=np.float64)
        try:
            parameter = matcher.compute_parameters(raw)
        except (IndexError, ValueError, RuntimeError):
            continue
        if parameter is None:
            continue
        parameter = np.asarray(parameter)
        keep = np.isfinite(parameter) & (parameter >= 0) & (parameter <= station[-1])
        position = raw[keep]
        used = parameter[keep]
        if len(used) < 5:
            continue
        if used[0] > used[-1]:
            used, position = used[::-1],position[::-1]
        if np.any(np.diff(used) < -.13):
            continue
        used, i = np.unique(np.maximum.accumulate(used), return_index=True)
        if used[-1] - used[0] < 2:
            continue
        sample = np.column_stack([np.interp(used, station, values) for values in guide.T])
        directions = np.column_stack([np.interp(used, station, values) for values in normal.T])
        delta = position[i] - sample
        good = np.linalg.norm(delta,axis=1) < .57
        lateral = (delta*directions).sum(1)
        row = np.interp(station, used, lateral, left=np.nan, right=np.nan)
        valid = np.interp(station, used, good.astype(float), left=0., right=0.) > .99
        row[~valid] = np.nan
        residuals.append(row)
        frames.append(frame)
    if len(frames) < min_votes:
        return curve, {}
    population = np.asarray(residuals)
    support = np.isfinite(population).sum(0)
    offset = np.zeros(len(station))
    valid = support >= min_votes
    if np.count_nonzero(valid) < 5:
        return curve, {}
    median = np.nanmedian(population[:,valid],axis=0)
    mad = np.nanmedian(np.abs(population[:,valid] - median),axis=0)
    offset[valid] = np.where(mad < .16,np.clip(median,-cap,cap),0.)
    edge = np.minimum(station, station[-1]-station)
    offset = gaussian_filter1d(offset,1.35) * np.minimum(edge/.90,1.) * gain
    arc = np.r_[0.,np.cumsum(np.linalg.norm(np.diff(curve,axis=0),axis=1))]
    correction = np.column_stack([np.interp(arc,station,dim) for dim in (offset[:,None]*normal).T])
    new = curve + correction
    max_dx = float(np.linalg.norm(correction,axis=1).max(initial=0.))
    if max_dx < .014 or not LineString(new).is_simple:
        return curve, {}
    before = curve_defects(arc_sample(curve, .20), False)
    after = curve_defects(arc_sample(new, .20), False)
    if any(b > a for a, b in zip(before, after, strict=True)):
        return curve, {}
    return new, {'accepted_frames':frames,'supported_stations':int(valid.sum()),
                 'max_change_m':max_dx,'guide_m':float(station[-1])}


def apply(fitted, *, scene, trajectory, config, classes=('boundary','divider'), gain=.52,
          max_elements=2, max_length=31., receipt=None):
    data = world_detections(scene,trajectory,classes,max(config.dataset.confid_thd,.52))
    order = []
    for i, item in enumerate(fitted):
        if item['cls_name'] not in classes or item['type']!='vectorized':
            continue
        xy = item['geom'][:,:2]
        length = segment_length(xy)
        if not 7.0 <= length <= max_length or not LineString(xy).is_simple:
            continue
        guide = arc_sample(xy,.36)
        choices = association(guide, data[item['cls_name']])
        if len(choices) >= 4:
            merit = sum(value for _,value,_,_ in choices)
            order.append((merit, i, xy, choices))
    results = list(fitted)
    accepted = []
    for _,i,xy,choices in sorted(order, key=lambda values:-values[0]):
        new, entry = align(xy, choices, gain=gain)
        if entry:
            original_path, revised_path = LineString(xy), LineString(new)
            neighbours = [LineString(record['geom'][:,:2]) for j,record in enumerate(results)
                          if j != i and record['cls_name'] in classes and record['type']=='vectorized']
            if any(revised_path.crosses(other) and not original_path.crosses(other) for other in neighbours):
                continue
            original = results[i]
            results[i] = {**original,'geom':np.column_stack([new,original['geom'][:,2:]])}
            accepted.append({**entry,'index':i,'class':results[i]['cls_name']})
            if max_elements is not None and len(accepted) >= max_elements:
                break
    if receipt is not None:
        receipt.extend(accepted)
    return results

