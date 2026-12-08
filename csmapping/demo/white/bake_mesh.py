"""Bake a crisp road-reflectance atlas and visible RGB onto actual LiDAR surfaces."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter, map_coordinates

from .static_lidar import camera_projection, facade_planes, lidar, terrain


TEXEL = 0.13
WHITE = np.array([255, 255, 255], np.float32)


def sample_grid(height, origin, step, xy, order=1):
    uv = (xy - origin) / step - .5
    return map_coordinates(height, (uv[:, 1], uv[:, 0]), order=order, mode="nearest", prefilter=False)


def new_geometry(xyz, intensity, lo, hi):
    ground_v, ground_f, base, ground, measured, valid, support = terrain(xyz, intensity, lo, hi)
    wall_v, wall_f, wall_base, fitted = facade_planes(xyz, lo, ground, valid, max(8000, 116_000 - len(ground_f)))
    return {
        "vertices": np.concatenate((ground_v, wall_v)).astype(np.float32),
        "triangles": np.concatenate((ground_f, wall_f + len(ground_v))).astype(np.int32),
        "colors": np.concatenate((base, wall_base)).astype(np.uint8),
        "face_kind": np.repeat([0, 1], [len(ground_f), len(wall_f)]).astype(np.uint8),
        "ground_origin": lo,
        "ground_cell": np.array(.44),
        "ground_height": ground,
        "ground_measured": measured,
        "ground_valid": valid,
    }, fitted


def reflectance_atlas(xyz, strength, ground, origin, cell, shape, z):
    height, width = shape
    support = np.abs(xyz[:, 2] - sample_grid(ground, origin, cell, xyz[:, :2])) < .13
    cells = np.floor((xyz[support, :2] - origin) / TEXEL).astype(np.int32)
    within = ((cells >= 0) & (cells < [width, height])).all(axis=1)
    cells = cells[within]
    intensity = strength[support][within]
    keys = cells[:, 1] * width + cells[:, 0]
    counts = np.bincount(keys, minlength=height * width).reshape(shape)
    sums = np.bincount(keys, weights=np.log1p(np.minimum(intensity, 105)), minlength=height * width).reshape(shape)
    known = counts > 0
    points = np.divide(sums, np.maximum(counts, 1)).astype(np.float32)
    distance, nearest = distance_transform_edt(~known, return_indices=True)
    nearby = points[tuple(nearest)]
    reflected = np.where(distance < 3.1, nearby, np.log1p(6.0))
    # Stay close to the native 13 cm samples. Wide filtering erases real paint stripes.
    reflected = gaussian_filter(reflected, .35)
    levels = np.clip((reflected - np.log1p(4.4)) / (np.log1p(49) - np.log1p(4.4)), 0, 1)
    # Modest actual geometric shading. This is per-texel local slope, without depth fog.
    dz_y, dz_x = np.gradient(gaussian_filter(z, 2.2), TEXEL, TEXEL)
    slope = np.clip(dz_x * 8 - dz_y * 13, -12, 12)
    color = np.array([161, 163, 164])[None, None, :] + levels[..., None] * [76, 75, 73] + slope[..., None]
    return color.astype(np.float32), known


def rgb_samples(positions, raw, streams):
    positions = positions.astype(np.float32, copy=False)
    total = np.zeros((len(positions), 3), dtype=np.float32)
    weights = np.zeros(len(positions), dtype=np.float32)
    frames = []
    for scene_name, sensors in streams.items():
        laser, cams = sensors["LIDAR_TOP"], sensors["CAM_FRONT"]
        timestamps = np.asarray([record["timestamp"] for record in laser])
        for record in cams[::7]:
            difference = np.abs(timestamps - record["timestamp"])
            idx = int(difference.argmin())
            if difference[idx] > 45_000:
                continue
            bgr = cv2.imread(str(raw / record["filename"]), cv2.IMREAD_REDUCED_COLOR_2)
            if bgr is None:
                continue
            h, w = bgr.shape[:2]
            pose = np.asarray(record["sensor_to_world"], np.float32)
            k = np.asarray(record["intrinsics"], np.float32)
            k[:2] *= np.array([w / record["width"], h / record["height"]], np.float32)[:, None]
            xyz, _ = lidar(raw, laser[idx])
            uv, depth = camera_projection(xyz, pose, k)
            good = (depth > 1) & (depth < 59) & ((uv >= 0) & (uv < [w, h])).all(axis=1)
            pxy = (uv[good] / 4).astype(np.int32)
            low = np.full(((h + 3) // 4, (w + 3) // 4), 1000, dtype=np.float32)
            np.minimum.at(low, (pxy[:, 1], pxy[:, 0]), depth[good])
            low = cv2.erode(low, np.ones((3, 3), np.uint8))
            uv, depth = camera_projection(positions, pose, k)
            good = (depth > 5) & (depth < 48) & ((uv >= [2, 2]) & (uv < [w - 3, h - 3])).all(axis=1)
            hits = np.flatnonzero(good)
            pxy = (uv[hits] / 4).astype(np.int32)
            measured = low[pxy[:, 1], pxy[:, 0]]
            seen = (measured < 950) & (depth[hits] - measured < .55 + depth[hits] * .020)
            hits = hits[seen]
            if not len(hits):
                continue
            coords = uv[hits].astype(np.int32)
            rgb = bgr[coords[:, 1], coords[:, 0], ::-1].astype(np.float32)
            # Set a weak, bounded exposure correction per actual observation.
            luma = rgb @ np.array([.2126, .7152, .0722], np.float32)
            mid = np.median(luma)
            gain = np.clip(118 / max(40, mid), .72, 1.28)
            factor = (.98 - .96 * ((coords[:, 0] - w / 2) / w) ** 2) * np.exp(-depth[hits] / 23)
            total[hits] += rgb * (factor * gain)[:, None]
            weights[hits] += factor
            frames.append({"scene": scene_name, "sample_data": record["token"], "timestamp_us": record["timestamp"],
                           "lidar_delta_us": int(timestamps[idx] - record["timestamp"]), "hits": len(hits)})
        print(f"{scene_name}: {len(frames)} combined calibrated CAM_FRONT views painted", flush=True)
    return total / np.maximum(weights[:, None], .001), weights > .035, frames


def bright_photo(rgb, scale=.30):
    luma = rgb @ np.array([.2126, .7152, .0722], np.float32)
    light = 157 + np.clip((luma - 31) / 183, 0, 1) * 76
    return light[:, None] + scale * (rgb - luma[:, None])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--sensors", type=Path, required=True)
    parser.add_argument("--returns", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--kind", choices=("single", "region"), required=True)
    parser.add_argument("--previous", type=Path)
    parser.add_argument("--extra-returns", type=Path)
    parser.add_argument("--sources", nargs="+")
    args = parser.parse_args()
    sources = args.sources or (("scene-0558",) if args.kind == "single" else ("scene-0582", "scene-0769"))
    streams = json.loads(args.sensors.read_text())
    with np.load(args.returns) as raw:
        xyz, intensity = raw["xyz"], raw["intensity"]
    extra_count = 0
    if args.extra_returns is not None:
        with np.load(args.extra_returns) as extra:
            added = extra["xyz"]
            inside = ((added[:, :2] >= [1193, 935]) & (added[:, :2] < [1293, 1035])).all(axis=1)
            xyz = np.concatenate((xyz, added[inside]))
            intensity = np.concatenate((intensity, extra["intensity"][inside]))
            extra_count = int(inside.sum())
    if args.previous is not None:
        with np.load(args.previous) as previous:
            pack = {key: previous[key] for key in previous.files if key != "camera_colored"}
        planes = None
    else:
        lo = np.array([1193., 935.])
        hi = np.array([1293., 1035.])
        pack, planes = new_geometry(xyz, intensity, lo, hi)
    print(f"{args.kind}: geometry ready, drawing road texture", flush=True)
    mesh_z = pack["ground_height"]
    origin = pack["ground_origin"]
    cell = pack["ground_cell"]
    height, width = np.ceil(np.asarray(mesh_z.shape) * cell / TEXEL).astype(int)
    x = origin[0] + (np.arange(width, dtype=np.float32) + .5) * TEXEL
    y = origin[1] + (np.arange(height, dtype=np.float32) + .5) * TEXEL
    xx, yy = np.meshgrid(x, y)
    flat_xy = np.column_stack((xx.ravel(), yy.ravel()))
    heights = sample_grid(mesh_z, origin, cell, flat_xy).reshape(height, width)
    valid = sample_grid(pack["ground_valid"].astype(np.float32), origin, cell, flat_xy, 0) > .5

    texture, reflectance = reflectance_atlas(xyz, intensity, mesh_z, origin, cell, (height, width), heights)
    use_texture = np.flatnonzero(valid)
    wall_v = np.flatnonzero(pack["vertices"][:, 2] - sample_grid(
        mesh_z, origin, cell, pack["vertices"][:, :2]) > .30)
    positions = pack["vertices"]
    facade_positions = positions[wall_v]
    ground_positions = np.column_stack((flat_xy[use_texture], heights.ravel()[use_texture]))
    rgb, painted, painted_frames = rgb_samples(
        np.concatenate((ground_positions, facade_positions)), args.raw, {name: streams[name] for name in sources}
    )
    ground_mask = painted[:len(ground_positions)]
    road_index = use_texture[ground_mask]
    flat = texture.reshape(-1, 3)
    flat[road_index] = .70 * flat[road_index] + .30 * bright_photo(rgb[:len(ground_positions)][ground_mask], .27)

    # Ridge and facade lighting use bounded local contrast, without fog or artificial walls/roofs.
    colors = np.full_like(pack["colors"], 197, dtype=np.uint8)
    sample_color = np.column_stack([sample_grid(texture[:, :, c], origin, TEXEL, positions[:, :2]) for c in range(3)])
    colors[:] = np.clip(sample_color, 0, 255).astype(np.uint8)
    colors[wall_v] = np.clip(np.asarray(pack["colors"][wall_v], float) * .29 + [182, 184, 186], 0, 255).astype(np.uint8)
    walls_seen = painted[len(ground_positions):]
    colors[wall_v[walls_seen]] = np.clip(.30 * colors[wall_v[walls_seen]] +
        .70 * bright_photo(rgb[len(ground_positions):][walls_seen], .46), 0, 255).astype(np.uint8)
    ground_vertices = np.unique(pack["triangles"][pack["face_kind"] == 0])
    if "opacity" in pack:
        ground_opacity = np.clip((pack["opacity"][ground_vertices] - .48) * 1.6 + .18, .18, 1.)
    else:
        support_distance = distance_transform_edt(~pack["ground_measured"])
        ground_opacity = np.clip(1.12 - .26 * sample_grid(support_distance, origin, cell, positions[ground_vertices, :2]),
                                 .28, 1.)
    opacity = np.full(len(positions), .62, np.float32)
    opacity[ground_vertices] = ground_opacity
    wall_height = positions[wall_v, 2]
    opacity[wall_v] = np.clip(.77 - np.maximum(wall_height - 3.4, 0) * .041, .34, .77)
    opacity[wall_v[walls_seen]] = np.clip(opacity[wall_v[walls_seen]] + .08, 0, .83)
    pack["opacity"], pack["colors"] = opacity, colors
    count_ground = int(np.sum(pack["face_kind"] == 0))
    count_facade = int(np.sum(pack["face_kind"] == 1))
    np.savez_compressed(args.output, **pack, road_texture=np.clip(texture, 0, 255).astype(np.uint8),
                        texture_origin=origin, texture_cell=TEXEL,
                        texture_returns=reflectance, photo_texels=road_index)
    receipt = {"asset": str(args.output), "scene_ids": sources, "world_xy_origin": origin.tolist(),
               "source_returns": len(xyz), "return_cache": str(args.returns),
               "extra_return_cache": str(args.extra_returns) if args.extra_returns else None,
               "extra_returns_inside_region": extra_count, "bounds_world_xy": [
                   origin.tolist(), (origin + np.asarray(mesh_z.shape[::-1]) * cell).tolist()],
               "world_ground_grid_m": float(cell), "road_texel_m": TEXEL,
               "terrain_triangles": count_ground, "facade_triangles": count_facade, "facade_patches": planes,
               "observed_reflectance_texels": int(reflectance.sum()), "camera_road_texels": len(road_index),
               "camera_facade_vertices": int(walls_seen.sum()), "camera_records": painted_frames,
               "terrain_height_world_z_percentiles": np.percentile(mesh_z[pack["ground_valid"]], [0, 5, 50, 95, 100]).tolist()}
    args.output.with_suffix(".json").write_text(json.dumps(receipt, indent=2) + "\n")
    print({key: value for key, value in receipt.items()
           if key not in ("camera_records", "facade_patches", "return_cache")}, flush=True)


if __name__ == "__main__":
    main()
