"""Fit bounded normal corrections to stable repeat observations."""

from collections import defaultdict
import warnings

import numpy as np
from scipy.ndimage import gaussian_filter1d, uniform_filter1d
from scipy.spatial import cKDTree
from shapely.geometry import LineString

def arc_samples(poly, step=0.20):
    points = np.asarray(poly)[:, :2]
    if len(points) < 2:
        return points, 0.0
    distances = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    keep = np.r_[True, np.diff(distances) > 1e-8]
    total = distances[-1]
    if total < 1e-8:
        return points[:1], 0.0
    dst = np.linspace(0, total, 1 + int(np.ceil(total / step)))
    return np.column_stack([np.interp(dst, distances[keep], points[keep, i]) for i in (0, 1)]), float(total)


def observation_directions(points):
    idx = np.arange(len(points))
    tangent = points[np.minimum(idx+2, len(points)-1)] - points[np.maximum(idx-2, 0)]
    return tangent / np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-9)


def _detection_trees(frames, trajectory, threshold, classes):
    result = defaultdict(list)
    for frame, pose in zip(frames, trajectory, strict=True):
        per_class, directions = defaultdict(list), defaultdict(list)
        for row in frame:
            if row['cls_name'] not in classes or row.get('confidence', 1.0) <= threshold:
                continue
            raw = row['geom'][:, :2] @ pose[:2, :2].T + pose[:2, 3]
            points, length = arc_samples(raw, .10)
            if length >= .7:
                per_class[row['cls_name']].append(points)
                directions[row['cls_name']].append(observation_directions(points))
        for name, group in per_class.items():
            pixels = np.concatenate(group)
            result[name].append((cKDTree(pixels), pixels, np.concatenate(directions[name])))
    return result


def proposed_normal_correction(base, tracks, *, cap, strength, repeat, r, mad, stable_share, keep_closed):
    result, total = arc_samples(base, .18)
    if total < 2.3:
        return base
    closed = np.linalg.norm(base[0]-base[-1]) < .08
    if closed and not keep_closed:
        return base
    tangent = observation_directions(result)
    normal = np.column_stack([-tangent[:, 1],tangent[:, 0]])
    values = []
    for cloud, coords, obs_tangent in tracks:
        dist, idx = cloud.query(result, distance_upper_bound=r)
        ok = np.isfinite(dist)
        if not ok.any():
            continue
        points = np.flatnonzero(ok)
        valid = np.abs(np.sum(tangent[points] * obs_tangent[idx[ok]], axis=1)) >= .92
        points = points[valid]
        signed = np.full(len(result), np.nan)
        signed[points] = np.sum((coords[idx[points]]-result[points]) * normal[points], axis=1)
        values.append(signed)
    if len(values) < repeat:
        return base
    array = np.asarray(values)
    n = np.isfinite(array).sum(axis=0)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        center = np.nanmedian(array, axis=0)
        mad_local = np.nanmedian(np.abs(array-center), axis=0)
    same_side = np.sum((array * center) > 0, axis=0)
    supported = (n >= repeat) & (mad_local < mad) & (same_side >= n*stable_share)
    if not supported.any():
        return base
    smooth = .45 / (total/(len(result)-1))
    offset = gaussian_filter1d(np.where(supported, np.clip(center,-cap,cap), 0), smooth)
    offset *= strength
    reliable = uniform_filter1d(supported.astype(float), max(3,int(smooth)*2+1))
    offset *= np.minimum(1.0,reliable/.75)
    ref_at = np.linspace(0, total, len(result))
    actual = np.r_[0,np.cumsum(np.linalg.norm(np.diff(base,axis=0),axis=1))]
    adjust = np.stack([np.interp(actual, ref_at, component) for component in (offset[:,None]*normal).T], axis=1)
    if closed:
        adjust[[0,-1]] = (adjust[0]+adjust[-1])*.5
    else:
        adjust *= np.minimum(1.0,np.minimum(actual,total-actual)/.45)[:,None]
    if np.max(np.linalg.norm(adjust, axis=1)) < .025:
        return base
    adjusted = base + adjust
    return base if not LineString(adjusted).is_simple else adjusted


def align_consensus(fitted, frames, trajectory, config, *, classes, wide=False):
    """Apply bounded corrections along the normal of well-observed curves."""
    data = _detection_trees(frames, trajectory, config.dataset.confid_thd, classes)
    settings = (dict(cap=.23, strength=.95, repeat=3, r=.45, mad=.15, stable_share=.65, keep_closed=True)
                if wide else dict(cap=.18, strength=.90, repeat=5, r=.45, mad=.10, stable_share=.68, keep_closed=False))
    result = []
    for row in fitted:
        geom = row["geom"]
        name = row["cls_name"]
        if name not in classes or row["type"] != "vectorized" or len(geom) < 4 or not LineString(geom[:, :2]).is_simple:
            result.append(row)
            continue
        xy = geom[:, :2]
        proposal = proposed_normal_correction(xy, data[name], **settings)
        result.append(row if proposal is xy else {**row, "geom": np.column_stack([proposal, geom[:, 2:]])})
    return result


def _collect_near(frames, trajectory, config, threshold, near_power):
    classes = defaultdict(list)
    patch_half = np.asarray(config.dataset.patch_size[::-1], dtype=float) / 2
    for frame, pose in zip(frames, trajectory, strict=True):
        samples = defaultdict(list)
        for record in frame:
            conf = record.get('confidence', 1.)
            if conf <= threshold:
                continue
            local, length = arc_samples(record['geom'], .11)
            if length < .6:
                continue
            world = local @ pose[:2, :2].T + pose[:2, 3]
            reliability = conf * conf * np.exp(-near_power * np.sum((local / patch_half)**2, axis=1))
            samples[record['cls_name']].append((world, observation_directions(world), reliability))
        for label, group in samples.items():
            points, directions, reliability = (np.concatenate(v) for v in zip(*group, strict=True))
            classes[label].append((cKDTree(points), points, directions, reliability))
    return classes


def _shift_near_vertices(xy, source, *, cap, radius, repeat, mad, share):
    samples, length = arc_samples(xy, .18)
    if length < 2.2 or len(samples) < 5:
        return xy
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
    sample_arc = np.linspace(0, length, len(samples))
    tangent = observation_directions(samples)
    normal = np.column_stack([-tangent[:,1],tangent[:,0]])
    residual = []
    weights = []
    for tree, positions, directions, confidence in source:
        distance, index = tree.query(samples, distance_upper_bound=radius)
        inside = np.flatnonzero(np.isfinite(distance))
        same = np.abs(np.sum(tangent[inside]*directions[index[inside]],axis=1))>.94
        inside = inside[same]
        if not len(inside):
            continue
        vector = (positions[index[inside]]-samples[inside])
        frame_r = np.full(len(samples), np.inf)
        frame_w = np.zeros(len(samples))
        frame_r[inside] = np.sum(vector * normal[inside], axis=1)
        frame_w[inside] = confidence[index[inside]]
        residual.append(frame_r)
        weights.append(frame_w)
    if len(weights) < repeat:
        return xy
    r, w = np.asarray(residual), np.asarray(weights)
    support = np.sum(w>0, axis=0)
    order = np.argsort(r, axis=0)
    sorted_w = np.take_along_axis(w, order, axis=0)
    sorted_r = np.take_along_axis(r, order, axis=0)
    total = np.sum(sorted_w, axis=0)
    median_index = np.argmax(np.cumsum(sorted_w,axis=0) >= .5*total, axis=0)
    target = np.take_along_axis(sorted_r, median_index[None],axis=0)[0]
    target[~np.isfinite(target)] = 0.0
    agree = np.sum(np.where(np.abs(r-target)<mad,w,0),axis=0)
    direction_agree = np.sum(np.where((r<0)==(target<0), w, 0),axis=0)
    valid = (support>=repeat) & (agree >= .55*total) & (direction_agree>=share*total)
    target[~valid] = 0.
    delta = gaussian_filter1d(np.clip(target, -cap, cap), .43/(length/(len(samples)-1)))
    delta *= np.minimum(1.,np.minimum(sample_arc,length-sample_arc)/.60)
    correction = np.column_stack([np.interp(arc, sample_arc, part) for part in (delta[:,None]*normal).T])
    if np.max(np.linalg.norm(correction,axis=1)) < .025:
        return xy
    out = xy + correction
    return out if LineString(out).is_simple else xy


def align_nearby(fitted, frames, trajectory, config):
    """Weight transverse residuals by confidence and proximity to the sensor."""
    collection = _collect_near(frames, trajectory, config, threshold=.60, near_power=3.0)
    result = []
    for row in fitted:
        geom = row["geom"]
        label = row["cls_name"]
        if row["type"] != "vectorized" or not LineString(geom[:, :2]).is_simple:
            result.append(row)
            continue
        xy = geom[:, :2]
        proposal = _shift_near_vertices(xy, collection[label], cap=.22, radius=.48, repeat=3, mad=.15, share=.68)
        result.append(row if proposal is xy else {**row, "geom": np.column_stack((proposal, geom[:, 2:]))})
    return result
