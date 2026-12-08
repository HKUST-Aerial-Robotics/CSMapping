"""Reproject surround-camera texture onto subdivided, measured LiDAR facade planes."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from .static_lidar import camera_projection, lidar


def refine(pack):
    vertices, colors, opacity = pack["vertices"], pack["colors"], pack["opacity"]
    face_kind = pack["face_kind"]
    facade = pack["triangles"][face_kind == 1]
    n = len(facade)
    edges = np.concatenate((facade[:, [0, 1]], facade[:, [1, 2]], facade[:, [2, 0]]))
    edges = np.sort(edges, axis=1)
    edges, inverse = np.unique(edges, axis=0, return_inverse=True)
    midpoint = (vertices[edges[:, 0]] + vertices[edges[:, 1]]) * .5
    mid_color = np.rint((colors[edges[:, 0]].astype(np.float32) + colors[edges[:, 1]]) * .5)
    mid_opacity = (opacity[edges[:, 0]] + opacity[edges[:, 1]]) * .5

    ab, bc, ca = (inverse + len(vertices)).reshape(3, n)
    a, b, c = facade.T
    subdivided = np.column_stack((np.r_[a, ab, ca, ab], np.r_[ab, b, bc, bc], np.r_[ca, bc, c, ca]))
    pack["vertices"] = np.concatenate((vertices, midpoint)).astype(np.float32)
    pack["colors"] = np.concatenate((colors, mid_color)).astype(np.uint8)
    pack["opacity"] = np.concatenate((opacity, mid_opacity)).astype(np.float32)
    old = pack["triangles"][face_kind == 0]
    pack["triangles"] = np.concatenate((old, subdivided)).astype(np.int32)
    pack["face_kind"] = np.r_[np.zeros(len(old), dtype=np.uint8), np.ones(len(subdivided), dtype=np.uint8)]

    # Antipodal camera weighting is valid for both sides of a single measured facade plane.
    normals = np.zeros_like(pack["vertices"])
    tri = pack["vertices"][subdivided]
    normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    for column in subdivided.T:
        np.add.at(normals, column, normal)
    use = np.unique(subdivided)
    local = normals[use]
    local /= np.maximum(.001, np.linalg.norm(local, axis=1, keepdims=True))
    return use, local


def project_visible(raw, streams, vertices, normals):
    total = np.zeros((len(vertices), 3), np.float32)
    count = np.zeros(len(vertices), np.float32)
    best = np.zeros((len(vertices), 3), np.float32)
    sharpness = np.zeros(len(vertices), np.float32)
    records = []
    for scene, sensors in streams.items():
        laser = sensors["LIDAR_TOP"]
        laser_time = np.array([row["timestamp"] for row in laser])
        for channel, frames in sensors["PHOTO_CAMERAS"].items():
            stride = 3 if channel == "CAM_FRONT" else 1
            for frame in frames[::stride]:
                best_laser = int(np.argmin(np.abs(laser_time - frame["timestamp"])))
                delay = int(laser_time[best_laser]) - frame["timestamp"]
                if abs(delay) > 45_000:
                    continue
                pose = np.asarray(frame["sensor_to_world"], np.float32)
                ray = pose[:3, 3] - vertices
                distance = np.linalg.norm(ray, axis=1)
                alignment = np.abs((ray * normals).sum(axis=1)) / np.maximum(1e-5, distance)
                in_range = (distance < 57) & (distance > 3.5) & (alignment > .19)
                if int(in_range.sum()) < 18:
                    continue
                k = np.asarray(frame["intrinsics"], np.float32)
                k[:2] *= .5
                uv, depth = camera_projection(vertices, pose, k)
                width, height = frame["width"] // 2, frame["height"] // 2
                good = in_range & (depth > 2.8) & ((uv >= [2, 2]) & (uv < [width - 3, height - 3])).all(axis=1)
                selected = np.flatnonzero(good)
                if len(selected) < 18:
                    continue
                bgr = cv2.imread(str(raw / frame["filename"]), cv2.IMREAD_REDUCED_COLOR_2)
                if bgr is None:
                    continue
                xyz, _ = lidar(raw, laser[best_laser])
                radar_uv, radar_depth = camera_projection(xyz, pose, k)
                hits = (radar_depth > 1) & (radar_depth < 72) & (
                    (radar_uv >= 0) & (radar_uv < [width, height])).all(axis=1)
                radar_xy = (radar_uv[hits] / 4).astype(np.int32)
                raster = np.full(((height + 3) // 4, (width + 3) // 4), 900, np.float32)
                np.minimum.at(raster, (radar_xy[:, 1], radar_xy[:, 0]), radar_depth[hits])
                raster = cv2.erode(raster, np.ones((3, 3), dtype=np.uint8))
                coords = (uv[selected] / 4).astype(int)
                evidence = raster[coords[:, 1], coords[:, 0]]
                passed = (evidence < 800) & (depth[selected] - evidence < .52 + .026 * depth[selected])
                passed &= (evidence - depth[selected]) < 1.6 + .045 * depth[selected]
                selected = selected[passed]
                if len(selected) < 8:
                    continue
                coords = uv[selected].astype(int)
                sampled = bgr[coords[:, 1], coords[:, 0], ::-1].astype(np.float32)
                measured_luma = bgr.reshape(-1, 3)[::61].mean(axis=1)
                gain = np.clip(123 / max(40., np.median(measured_luma)), .79, 1.33)
                score = alignment[selected] ** 2.2 * np.exp(-distance[selected] / 22)
                relevant = score > sharpness[selected]
                best[selected[relevant]] = sampled[relevant] * gain
                sharpness[selected[relevant]] = score[relevant]
                total[selected] += gain * sampled * score[:, None]
                count[selected] += score
                records.append({"scene": scene, "camera": channel, "token": frame["token"],
                                "lidar_time_delta_us": delay, "painted_vertices": len(selected)})
        print(scene, len(records), "cumulative source camera exposures", flush=True)
    averaged = total / np.maximum(count[:, None], .001)
    return best * .63 + averaged * .37, sharpness > .009, records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--asset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sensors", type=Path, required=True)
    parser.add_argument("--scene", action="append", required=True)
    args = parser.parse_args()
    sensors = json.loads(args.sensors.read_text())
    with np.load(args.asset) as main:
        pack = {key: main[key] for key in main.files}
    wall_vertices, normals = refine(pack)
    projected, valid, exposures = project_visible(args.raw, {name: sensors[name] for name in args.scene},
                                                   pack["vertices"][wall_vertices], normals)
    paint = wall_vertices[valid]
    luma = projected[valid] @ np.array([.2126, .7152, .0722])
    # An open daylight viewport can retain the road's cool neutrals and genuine brick hues.
    detail = 50 + .77 * luma[:, None] + .68 * (projected[valid] - luma[:, None])
    pack["colors"][paint] = np.clip(detail, 35, 246).astype(np.uint8)
    walls = pack["opacity"][wall_vertices]
    pack["opacity"][wall_vertices] = np.maximum(.37, walls * .84)
    tr = np.maximum(pack["vertices"][paint, 2] - 5, 0)
    pack["opacity"][paint] = np.clip(.93 - tr * .032, .73, .93)
    pack["camera_facades"] = paint
    np.savez_compressed(args.output, **pack)
    details = {"asset": str(args.output), "source_mesh": str(args.asset), "sources": args.scene,
               "facade_vertices": len(wall_vertices), "facade_vertices_with_visible_rgb": int(valid.sum()),
               "facade_triangles": int((pack["face_kind"] == 1).sum()),
               "terrain_triangles": int((pack["face_kind"] == 0).sum()),
               "painted_frame_count_by_camera": {channel: sum(item["camera"] == channel for item in exposures)
                                                 for channel in sorted({item["camera"] for item in exposures})},
               "camera_exposures": exposures}
    args.output.with_suffix(".json").write_text(json.dumps(details, indent=2) + "\n")
    print({key: val for key, val in details.items() if key != "camera_exposures"}, flush=True)


if __name__ == "__main__":
    main()
