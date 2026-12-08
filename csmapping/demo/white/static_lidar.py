"""Mesh the measured terrain and supported vertical faces of one nuScenes drive."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import cv2
import ijson
import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter, median_filter
from scipy.spatial.transform import Rotation


DYNAMIC_PREFIXES = ("vehicle.", "human.", "animal", "movable_object.")
CELL = 0.44


def rows(path):
    with path.open("rb") as stream:
        yield from ijson.items(stream, "item", use_float=True)


def object_tracks(raw, samples):
    database = raw / "v1.0-trainval"
    categories = {a["token"]: a["name"] for a in rows(database / "category.json")}
    instances = {a["token"]: categories[a["category_token"]] for a in rows(database / "instance.json")}
    tracks = defaultdict(list)
    for row in rows(database / "sample_annotation.json"):
        token = row["instance_token"]
        if row["sample_token"] in samples and instances[token].startswith(DYNAMIC_PREFIXES):
            tracks[token].append(row)
    result = []
    for track in tracks.values():
        track.sort(key=lambda a: samples[a["sample_token"]])
        times = np.array([samples[a["sample_token"]] for a in track], dtype=np.int64)
        centers = np.array([a["translation"] for a in track])
        sizes = np.array([a["size"] for a in track])[:, [1, 0, 2]]
        rotation = np.array([a["rotation"] for a in track])[:, [1, 2, 3, 0]]
        yaw = np.unwrap(Rotation.from_quat(rotation).as_euler("zyx")[:, 0])
        result.append((times, centers, sizes, yaw))
    return result


def lidar(raw, record):
    data = np.fromfile(raw / record["filename"], dtype=np.float32).reshape(-1, 5)
    transform = np.asarray(record["sensor_to_world"])
    xyz = (data[:, :3] @ transform[:3, :3].T + transform[:3, 3]).astype(np.float32)
    return xyz, data


def remove_objects(xyz, time, tracks):
    static = np.ones(len(xyz), bool)
    for times, centers, sizes, yaw in tracks:
        if time < times[0] - 220_000 or time > times[-1] + 220_000:
            continue
        right = min(len(times) - 1, np.searchsorted(times, time, side="right"))
        left = max(0, right - 1)
        t = 0 if right == left else np.clip((time - times[left]) / (times[right] - times[left]), 0, 1)
        center = centers[left] + t * (centers[right] - centers[left])
        bounds = (sizes[left] + t * (sizes[right] - sizes[left])) / 2 + [.35, .28, .12]
        angle = yaw[left] + t * (yaw[right] - yaw[left])
        close = np.flatnonzero(static & (np.abs(xyz[:, 0] - center[0]) < np.hypot(*bounds[:2])) &
                              (np.abs(xyz[:, 1] - center[1]) < np.hypot(*bounds[:2])) &
                              (np.abs(xyz[:, 2] - center[2]) < bounds[2]))
        local = xyz[close, :2] - center[:2]
        c, s = np.cos(angle), np.sin(angle)
        within = (np.abs(c * local[:, 0] + s * local[:, 1]) < bounds[0]) & (
            np.abs(-s * local[:, 0] + c * local[:, 1]) < bounds[1])
        static[close[within]] = False
    return static


def observe(raw, sensors, lo, hi, stride):
    tracks = object_tracks(raw, sensors["sample_timestamps"])
    xyz_chunks, intensity_chunks = [], []
    stats = []
    for index, record in enumerate(sensors["LIDAR_TOP"][::stride]):
        world, scan = lidar(raw, record)
        horizontal_range = np.linalg.norm(scan[:, :2], axis=1)
        cropped = (horizontal_range > 2.3) & (horizontal_range <= 48) & (
            (world[:, :2] >= lo) & (world[:, :2] < hi)).all(axis=1)
        cropped &= (world[:, 2] > -1.15) & (world[:, 2] < 17)
        world, strength = world[cropped], scan[cropped, 3]
        keep = remove_objects(world, record["timestamp"], tracks)
        xyz_chunks.append(world[keep])
        intensity_chunks.append(strength[keep])
        stats.append((record["token"], record["timestamp"], len(keep), int(np.count_nonzero(~keep))))
        if index % 40 == 0:
            print(f"Collected {index + 1} scans", flush=True)
    return np.concatenate(xyz_chunks), np.concatenate(intensity_chunks), stats, len(tracks)


def quad_faces(index, active, z=None, max_step=.55):
    a, b, c, d = index[:-1, :-1], index[:-1, 1:], index[1:, 1:], index[1:, :-1]
    active_a, active_b, active_c, active_d = active[:-1, :-1], active[:-1, 1:], active[1:, 1:], active[1:, :-1]
    valid_abc = active_a & active_b & active_c
    valid_acd = active_a & active_c & active_d
    if z is not None:
        za, zb, zc, zd = z[:-1, :-1], z[:-1, 1:], z[1:, 1:], z[1:, :-1]
        valid_abc &= (np.abs(za - zb) < max_step) & (np.abs(zb - zc) < max_step) & (np.abs(za - zc) < max_step)
        valid_acd &= (np.abs(za - zc) < max_step) & (np.abs(zc - zd) < max_step) & (np.abs(za - zd) < max_step)
    return np.concatenate((np.column_stack((a[valid_abc], b[valid_abc], c[valid_abc])),
                           np.column_stack((a[valid_acd], c[valid_acd], d[valid_acd]))), axis=0)


def terrain(xyz, intensity, lo, hi):
    shape = np.ceil((hi - lo) / CELL).astype(int)
    nx, ny = shape
    cells = np.floor((xyz[:, :2] - lo) / CELL).astype(np.int32)
    keep = (xyz[:, 2] < .85) & (xyz[:, 2] > -.9)
    x, y = cells[keep].T
    z = xyz[keep, 2]
    packed = y * nx + x
    sorter = np.lexsort((z, packed))
    ids, starts, counts = np.unique(packed[sorter], return_index=True, return_counts=True)
    q = sorter[starts + ((counts - 1) * .2).astype(int)]
    measured = np.full(nx * ny, np.nan, dtype=np.float32)
    measured[ids[counts >= 2]] = z[q[counts >= 2]]
    measured = measured.reshape(ny, nx)
    finite = np.isfinite(measured)
    distance, neighbor = distance_transform_edt(~finite, return_indices=True)
    nearby = measured[tuple(neighbor)]
    median = median_filter(nearby, size=5)
    credible = finite & (np.abs(nearby - median) < .38)
    distance, neighbor = distance_transform_edt(~credible, return_indices=True)
    nearest = measured[tuple(neighbor)]
    smoothed = gaussian_filter(nearest, .72)
    height = np.where(credible, .42 * measured + .58 * smoothed, smoothed)
    active = distance <= 2.6

    # Only compare reflectance for returns near the measured surface.
    picked = (np.abs(xyz[:, 2] - height[cells[:, 1], cells[:, 0]]) < .13) & (xyz[:, 2] < 1)
    strength = intensity[picked]
    xx, yy = cells[picked].T
    keys = yy * nx + xx
    weight = np.bincount(keys, minlength=nx * ny)
    summed = np.bincount(keys, weights=np.clip(strength, 0, 100), minlength=nx * ny)
    measured_strength = np.divide(summed, np.maximum(weight, 1)).reshape(ny, nx)
    reflectance = gaussian_filter(np.log1p(measured_strength), .58)
    reflectance = np.clip((reflectance - 1.3) / 2.5, 0, 1)
    base = np.array([40, 47, 54]) + reflectance[..., None] * np.array([24, 24, 26])
    xx, yy = np.meshgrid(np.arange(nx), np.arange(ny))
    vertices = np.stack((lo[0] + (xx + .5) * CELL, lo[1] + (yy + .5) * CELL, height), axis=2)
    index = np.cumsum(active, axis=None).reshape(active.shape) - 1
    faces = quad_faces(index, active, height)
    return vertices[active], faces, base[active], height, credible, active, distance


def facade_planes(xyz, lo, ground, active, max_faces):
    cells = np.floor((xyz[:, :2] - lo) / CELL).astype(np.int32)
    above = xyz[:, 2] - ground[cells[:, 1], cells[:, 0]]
    source = xyz[(above > .55) & (above < 13.5)]
    bin_xyz = np.floor(source / [.33, .33, .57]).astype(np.int32)
    _, indices, counts = np.unique(bin_xyz, axis=0, return_index=True, return_counts=True)
    points = source[indices[counts >= 3]]
    rng = np.random.default_rng(531)
    all_vertices, all_faces, all_colors = [], [], []
    offset = 0
    details = []
    for _ in range(11):
        if len(points) < 230 or max_faces < 300:
            break
        test = points[rng.choice(len(points), min(len(points), 9500), replace=False), :2]
        pairs = test[rng.integers(len(test), size=(2, 256))]
        vectors = pairs[1] - pairs[0]
        length = np.linalg.norm(vectors, axis=1)
        valid_pairs = length > 7
        normal = vectors[valid_pairs][:, [1, 0]] * [-1, 1] / length[valid_pairs, None]
        if not len(normal):
            break
        residual = np.abs(test @ normal.T - np.sum(pairs[0, valid_pairs] * normal, axis=1))
        best = np.argmax(np.count_nonzero(residual < .23, axis=0))
        normal = normal[best]
        near = np.abs((points[:, :2] - pairs[0, valid_pairs][best]) @ normal) < .25
        inliers = points[near]
        points = points[~near]
        if len(inliers) < 130 or np.ptp(inliers[:, 2]) < 2.0:
            continue
        center = np.mean(inliers[:, :2], axis=0)
        _, _, v = np.linalg.svd(inliers[:, :2] - center, full_matrices=False)
        tangent = v[0]
        horizontal = (inliers[:, :2] - center) @ tangent
        ht = inliers[:, 2]
        u0, z0 = np.min(horizontal), np.min(ht)
        step = .64
        u, z = (np.floor((horizontal - u0) / step).astype(int), np.floor((ht - z0) / step).astype(int))
        occupancy = np.zeros((z.max() + 1, u.max() + 1), dtype=bool)
        occupancy[z, u] = True
        dist = distance_transform_edt(~occupancy)
        nz, nu = occupancy.shape
        used = dist <= 1.03
        columns = (occupancy.sum(axis=0) >= 3)
        used &= (columns | np.r_[False, columns[:-1]] | np.r_[columns[1:], False])[None, :]
        zz, uu = np.mgrid[:nz, :nu]
        wall_xy = center + (u0 + (uu[..., None] + .5) * step) * tangent
        wall_z = z0 + (zz + .5) * step
        vertices = np.dstack((wall_xy, wall_z))[used]
        index = np.cumsum(used, axis=None).reshape(used.shape) - 1
        faces = quad_faces(index, used)
        if len(faces) < 34 or len(faces) > max_faces:
            continue
        slope = abs(np.dot(v[1], np.array([.61, -.79])))
        base_color = np.array([66, 76, 86]) + 29 * slope
        colors = np.tile(base_color, (len(vertices), 1))
        all_vertices.append(vertices)
        all_faces.append(faces + offset)
        all_colors.append(colors)
        offset += len(vertices)
        max_faces -= len(faces)
        details.append({"vertices": len(vertices), "triangles": len(faces), "observed_voxels": len(inliers)})
    if not all_faces:
        return np.empty((0, 3)), np.empty((0, 3), dtype=int), np.empty((0, 3)), details
    return np.concatenate(all_vertices), np.concatenate(all_faces), np.concatenate(all_colors), details


def camera_projection(world, pose, intrinsics):
    camera = (world - pose[:3, 3]) @ pose[:3, :3]
    depth = camera[:, 2]
    projection = camera @ intrinsics.T
    uv = projection[:, :2] / np.maximum(.05, depth[:, None])
    return uv, depth


def colorize(vertices, base, raw, sensors):
    cam = sensors["CAM_FRONT"]
    returns = sensors["LIDAR_TOP"]
    lidar_times = np.asarray([x["timestamp"] for x in returns], dtype=np.int64)
    accum = np.zeros_like(base)
    weights = np.zeros(len(base))
    frames = []
    for record in cam[::6]:
        idx = int(np.argmin(np.abs(lidar_times - record["timestamp"])))
        if abs(int(lidar_times[idx]) - record["timestamp"]) > 45_000:
            continue
        bgr = cv2.imread(str(raw / record["filename"]), cv2.IMREAD_REDUCED_COLOR_2)
        if bgr is None:
            continue
        h, w = bgr.shape[:2]
        camera_to_world = np.asarray(record["sensor_to_world"])
        intrinsics = np.asarray(record["intrinsics"]).copy()
        intrinsics[:2] *= np.array([w / record["width"], h / record["height"]])[:, None]
        xyz, _ = lidar(raw, returns[idx])
        uv, depth = camera_projection(xyz, camera_to_world, intrinsics)
        good = (depth > 1) & (depth < 60) & ((uv >= 0) & (uv < [w, h])).all(axis=1)
        xy = (uv[good] / 5).astype(int)
        surface_depth = np.full(((h + 4) // 5, (w + 4) // 5), 10_000, np.float32)
        np.minimum.at(surface_depth, (xy[:, 1], xy[:, 0]), depth[good])
        surface_depth = cv2.erode(surface_depth, np.ones((3, 3), np.uint8))
        uv, depth = camera_projection(vertices, camera_to_world, intrinsics)
        good = (depth > 4) & (depth < 43) & ((uv >= [2, 2]) & (uv < [w - 3, h - 3])).all(axis=1)
        selected = np.flatnonzero(good)
        xy = (uv[selected] / 5).astype(int)
        measured = surface_depth[xy[:, 1], xy[:, 0]]
        seen = (measured < 900) & (depth[selected] - measured < .65 + depth[selected] * .022)
        selected = selected[seen]
        if not len(selected):
            continue
        coords = uv[selected].astype(np.int32)
        sampled = bgr[coords[:, 1], coords[:, 0], ::-1]
        margin = 1 - np.abs(coords[:, 0] / w - .5) * 1.3
        impact = margin * np.exp(-depth[selected] / 25)
        accum[selected] += sampled * impact[:, None]
        weights[selected] += impact
        frames.append({"token": record["token"], "timestamp": record["timestamp"],
                       "lidar_time_delta_us": int(lidar_times[idx]) - record["timestamp"], "surface_vertices": len(selected)})
    observed = weights > .025
    rgb = accum[observed] / weights[observed, None]
    gray = (rgb @ np.array([.21, .71, .08]))[:, None]
    muted = .55 * rgb + .45 * gray
    base[observed] = base[observed] * .45 + (.53 * muted + [14, 20, 28]) * .55
    return np.clip(base, 0, 255).astype(np.uint8), observed, frames


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--sensors", type=Path, required=True)
    parser.add_argument("--scene-map", type=Path, required=True)
    parser.add_argument("--scene", default="scene-0558")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stride", type=int, default=2)
    parser.add_argument("--reuse-returns", action="store_true")
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    scene = json.loads(args.scene_map.read_text())
    sensors = json.loads(args.sensors.read_text())[args.scene]
    lo, hi = np.asarray(scene["limits"])
    lo, hi = lo - 2.4, hi + 2.4
    returns_path = out / "static-returns.npz"
    filter_path = out / "filters.json"
    if args.reuse_returns:
        with np.load(returns_path) as cache:
            xyz, intensity = cache["xyz"], cache["intensity"]
        filters = json.loads(filter_path.read_text())
    else:
        xyz, intensity, observations, tracks = observe(args.raw, sensors, lo, hi, args.stride)
        np.savez(returns_path, xyz=xyz, intensity=intensity)
        filters = {"annotations": tracks, "scan_stride": args.stride,
                   "scans": [{"token": token, "timestamp_us": time, "cropped_returns": total,
                              "removed_dynamic_box_returns": removed} for token, time, total, removed in observations]}
        filter_path.write_text(json.dumps(filters, indent=2) + "\n")
    print(f"Meshing {len(xyz):,} static returns", flush=True)
    ground_v, ground_f, ground_rgb, ground, measured, active, support = terrain(xyz, intensity, lo, hi)
    # Large drives can fill the 96k-triangle budget with terrain alone; keep at least 24k for facades.
    wall_v, wall_f, wall_rgb, details = facade_planes(xyz, lo, ground, active, max(24_000, 96_000 - len(ground_f)))
    vertices = np.concatenate((ground_v, wall_v)).astype(np.float32)
    triangles = np.concatenate((ground_f, wall_f + len(ground_v))).astype(np.int32)
    face_kind = np.concatenate((np.zeros(len(ground_f), np.uint8), np.ones(len(wall_f), np.uint8)))
    colors, observations, frames = colorize(vertices, np.concatenate((ground_rgb, wall_rgb)), args.raw, sensors)
    ground_opacity = np.clip(1.2 - .19 * support[active], .52, 1.0)
    opacity = np.r_[ground_opacity, np.full(len(wall_v), .9)].astype(np.float32)
    np.savez_compressed(out / f"{args.scene}-static-mesh.npz", vertices=vertices, triangles=triangles, colors=colors,
                        opacity=opacity, face_kind=face_kind, camera_colored=observations,
                        ground_origin=lo, ground_cell=CELL, ground_height=ground, ground_measured=measured,
                        ground_valid=active)
    total_box = sum(row["removed_dynamic_box_returns"] for row in filters["scans"])
    local = np.array([record["ego_to_world"] for record in sensors["LIDAR_TOP"]])[::18, :2, 3]
    grid = np.clip(((local - lo) / CELL).astype(int), 0, np.array(ground.shape[::-1]) - 1)
    track_ground = ground[grid[:, 1], grid[:, 0]]
    receipt = {"scene": args.scene, "coordinate_frame": "nuScenes world XYZ metres",
               "bounds_xy": [lo.tolist(), hi.tolist()], "sample_count": len(filters["scans"]),
               "static_returns": len(xyz), "masked_dynamic_returns": total_box,
               "masked_object_tracks": filters["annotations"], "triangle_count": len(triangles),
               "terrain_triangles": len(ground_f), "facade_triangles": len(wall_f), "facade_patches": details,
               "camera_colored_vertices": int(observations.sum()), "camera_frames": frames,
               "measured_ground_vertices": int(measured.sum()), "active_ground_vertices": int(active.sum()),
               "track_ground_z_percentiles": np.percentile(track_ground, [0, 5, 50, 95, 100]).tolist(),
               "ground_grid_resolution_metres": CELL,
               "terrain_fill_max_distance_metres": 2.6 * CELL,
               "terrain_source": "low LiDAR returns, locally supported 2.5D mesh",
               "facade_source": "vertical planes fit to observed high returns; no generated roofs",
               "raw_root": str(args.raw), "inputs": [str(args.sensors), str(args.scene_map)]}
    (out / "mesh-validation.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print({k: receipt[k] for k in ("sample_count", "static_returns", "masked_dynamic_returns", "terrain_triangles",
                                  "facade_triangles", "camera_colored_vertices", "track_ground_z_percentiles")}, flush=True)


if __name__ == "__main__":
    main()
