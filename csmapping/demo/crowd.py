"""Render the local crowdsourced mapping teaser from recorded drives and eval states."""

import argparse
from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path
import tempfile

import cv2
import h5py
import numpy as np

from csmapping.demo.common import (
    BACKGROUND, INK, MUTED, NEAR_CLIP, PALETTE, TRACE, Camera, VideoWriter, follow_pose,
    frustum, image_inset, point_cloud, text, trajectory, verify_video,
)
from csmapping.demo.crowd_data import content_digest, export, observed_foreground
from csmapping.demo.nuscenes import nearest_record, read_scene_sensors


DRIVE_A = (142, 246, 213)
DRIVE_B = (255, 161, 144)
OVERLAP = (211, 194, 255)
SECONDARY = (86, 112, 131)
FOLLOW_END, MERGE_END, COVER_END, INIT_END, INV_END, OPT_END, FINAL_END, END = (
    14.0, 21.0, 35.0, 38.0, 40.0, 48.0, 50.0, 56.0,
)


def ease(progress):
    progress = np.clip(progress, 0.0, 1.0)
    return progress**2 * (3 - 2 * progress)


def mix(start, end, progress):
    return start * (1 - progress) + end * progress


def blend_color(first, last, alpha):
    return tuple(map(int, np.rint(mix(np.asarray(first), np.asarray(last), alpha))))


@dataclass
class ShiftedCamera:
    camera: Camera
    offset: tuple[float, float]

    @property
    def width(self):
        return self.camera.width

    @property
    def height(self):
        return self.camera.height

    def project(self, points):
        xy, depth = self.camera.project(points)
        return xy + self.offset, depth


def surface_texture(semantic, *, coverage=None, pair=None):
    """Convert world-X/world-Y grid storage to north-up display pixels."""
    # Textures carry premultiplied RGB and opacity so edges blend cleanly when projected.
    foliage = np.full((256, 256, 3), (18, 30, 43), dtype=np.float32)
    alpha = np.full((256, 256), 0.25, dtype=np.float32)
    major = np.rint(np.linspace(0, 255, 11)).astype(int)
    foliage[major, :, :] = (47, 66, 83)
    foliage[:, major, :] = (47, 66, 83)
    foliage[(0, -1), :, :] = (103, 137, 157)
    foliage[:, (0, -1), :] = (103, 137, 157)
    alpha[(0, -1), :] = 0.82
    alpha[:, (0, -1)] = 0.82
    if coverage is not None:
        foliage[coverage] = mix(foliage[coverage], np.array((41, 74, 90)), 0.74)
        alpha[coverage] = 0.49
    if pair is not None:
        first, last = pair
        for mask, color, level in ((first & ~last, DRIVE_A, 0.50), (last & ~first, DRIVE_B, 0.50),
                                   (first & last, OVERLAP, 0.65)):
            foliage[mask] = mix(foliage[mask], np.asarray(color), 0.20)
            alpha[mask] = level
    semantic = np.asarray(semantic, dtype=np.uint8)
    color = np.max(semantic[:, :, :, None] * np.asarray(PALETTE, dtype=np.uint8)[:, None, None, :], axis=0)
    active = semantic.any(axis=0)
    # The soft halo is composed separately from occupied cells.
    glow = cv2.GaussianBlur(color, (5, 5), 0.82).astype(np.float32) / 4
    premultiplied = foliage * alpha[:, :, None] + glow
    premultiplied[active] = color[active] * 0.96
    alpha[active] = 0.96
    rgba = np.dstack((np.clip(premultiplied, 0, 255), alpha * 255)).astype(np.uint8)
    return np.ascontiguousarray(rgba.transpose(1, 0, 2)[::-1])


def _clip_near(corners, depth):
    visible = []
    for first, second, z_a, z_b in zip(corners, np.roll(corners, -1, axis=0), depth, np.roll(depth, -1), strict=True):
        if z_a > NEAR_CLIP:
            visible.append(first)
        if (z_a > NEAR_CLIP) != (z_b > NEAR_CLIP):
            visible.append(mix(first, second, (NEAR_CLIP - z_a) / (z_b - z_a)))
    return np.array(visible)


def project_surface(canvas, camera, texture, center, *, opacity=1.0):
    if opacity <= 0:
        return
    # A raster pixel is the center of its 100/256 m cell.
    half = 50 - 50 / 256
    corners = np.array([[-half, half, 0.08], [half, half, 0.08], [half, -half, 0.08], [-half, -half, 0.08]])
    corners[:, :2] += center
    dest, depth = camera.project(corners)
    hull = _clip_near(corners, depth)
    if len(hull) < 3:
        return
    xy, _ = camera.project(hull)
    x0, y0 = np.maximum(np.floor(xy.min(axis=0)), 0).astype(int)
    x1, y1 = np.minimum(np.ceil(xy.max(axis=0)) + 1, [camera.width, camera.height]).astype(int)
    if x1 <= x0 or y1 <= y0:
        return
    offset = np.array([x0, y0])
    source = np.array([[0, 0], [255, 0], [255, 255], [0, 255]], np.float32)
    transform = cv2.getPerspectiveTransform(source, (dest - offset).astype(np.float32))
    warped = cv2.warpPerspective(texture, transform, (x1 - x0, y1 - y0))
    if (depth < NEAR_CLIP).any():
        clip = np.zeros((y1 - y0, x1 - x0), np.uint8)
        cv2.fillConvexPoly(clip, np.rint(np.clip(xy - offset, -30000, 30000)).astype(np.int32), 1)
        warped *= clip[:, :, None]
    patch = canvas[y0:y1, x0:x1]
    alpha = np.rint(warped[:, :, 3:4] * opacity).astype(np.uint16)
    colors = np.rint(warped[:, :, :3] * opacity).astype(np.uint16)
    patch[:] = np.minimum(((255 - alpha) * patch + 127) // 255 + colors, 255).astype(np.uint8)


def _cloud(canvas, camera, xyz, *, scale, opacity=1.0):
    if opacity <= 0:
        return
    low = xyz[:, 2] < 1.2
    point_cloud(canvas, camera, xyz[low], color=(90, 120, 142), strength=0.55 * opacity,
                radius=1 if scale >= .85 else 0)
    point_cloud(canvas, camera, xyz[~low], color=(121, 153, 179), strength=0.66 * opacity,
                radius=1 if scale >= .85 else 0)


def path_with_endpoint(canvas, camera, points, color, scale=1, *, dot=True, active=False):
    trajectory(canvas, camera, points, blend_color(BACKGROUND, color, .27), width=6 * scale)
    trajectory(canvas, camera, points, color, width=(3 if active else 2) * scale)
    if dot:
        xy, depth = camera.project(points[-1:])
        x, y = np.rint(xy[0]).astype(int)
        if depth[0] > NEAR_CLIP and -8 <= x <= camera.width + 8 and -8 <= y <= camera.height + 8:
            cv2.circle(canvas, (x, y), max(2, round(6 * scale)), color, 1, cv2.LINE_AA)
            cv2.circle(canvas, (x, y), max(1, round(2.5 * scale)), color, -1, cv2.LINE_AA)


class Replay:
    def __init__(self, asset_dir, raw_root, algorithm_path, width, height, *, preview=False):
        self.asset_dir = asset_dir
        self.raw_root = raw_root
        self.inputs = json.loads((asset_dir / "observations.json").read_text())
        self.width, self.height = width, height
        self.scale = height / 1080
        self.opening = self.inputs["opening_sessions"]
        self.order = self.inputs["playback_order"]
        self.sensors = read_scene_sensors(asset_dir / "opening-sensors.json")
        self.camera_times = {
            name: np.array([row["timestamp"] for row in self.sensors[name]["CAM_FRONT"]]) for name in self.opening
        }
        self.lidar_times = {
            name: np.array([row["timestamp"] for row in self.sensors[name]["LIDAR_TOP"]]) for name in self.opening
        }
        self.ego_poses = {
            name: np.array([row["ego_to_world"] for row in self.sensors[name]["CAM_FRONT"]]) for name in self.opening
        }
        self.frames, self.poses, self.times, self.ids, self.point_clouds, self.cloud_times = {}, {}, {}, {}, {}, {}
        self.data = h5py.File(asset_dir / "observations.h5", "r")
        self.center = self.data["center"][:]
        for name in self.order:
            row = self.data[name]
            self.frames[name] = row["cumulative"]
            self.poses[name] = row["poses"][:]
            self.times[name] = row["timestamps"][:]
            self.ids[name] = row["local_ids"][:]
            if name in self.opening:
                self.point_clouds[name] = row["cloud"][:]
                self.cloud_times[name] = row["cloud_timestamps"][:]
        self.cloud = np.concatenate(list(self.point_clouds.values()))
        self.final_counts = [self.frames[name][-1] for name in self.order]
        self.prefix = [np.zeros_like(self.final_counts[0])]
        for counts in self.final_counts:
            self.prefix.append(self.prefix[-1] + counts)
        self.frame_counts = np.cumsum([0] + [len(self.frames[name]) for name in self.order])
        with np.load(algorithm_path) as frozen:
            self.algorithm = {key: frozen[key] for key in frozen.files}
        self.preview = preview
        self.threshold = 0.5
        self.optimization_steps = self.algorithm.get("iteration_steps", np.empty(0, np.int32))
        self.optimization = self.algorithm.get("iteration_maps", ())
        if len(self.optimization_steps) != len(self.optimization) or (not preview and not len(self.optimization_steps)):
            raise ValueError("Final render needs the actual sampled optimizer states")
        if len(self.optimization_steps) and (
            np.any(np.diff(self.optimization_steps) <= 0) or self.optimization_steps[0] < 1
            or self.optimization_steps[-1] != 60
            or not np.array_equal(self.optimization[-1] > self.threshold, self.algorithm["optimized_map"])
        ):
            raise ValueError("Invalid optimizer snapshot order or mismatch at step 60")
        if not np.array_equal(self.data["gt_map"][:], self.algorithm["gt_map"]):
            raise ValueError("Full GT does not belong to the exported observation region")
        self.map_scores = {name: self.full_iou(self.algorithm[name]) for name in ("initial_map", "optimized_map")}
        first, last = self.final_counts[:2]
        self.joined = surface_texture(observed_foreground(first + last), pair=(first[-1] > 0, last[-1] > 0))
        self.level = 100 / (2 * np.tan(np.deg2rad(42) / 2) * 0.80)
        self.shared_target = np.r_[self.center + [-10, -10], 0.0]
        self.shared_eye = self.shared_target + [-36, -48, 72]
        self.fixed_eye = np.r_[self.center, self.level]
        self.fixed_target = np.r_[self.center, 0.08]
        self.overhead_up = np.array([0.0, 1.0, 0.0])

    def px(self, amount):
        return round(amount * self.scale)

    def title(self, canvas, stage, *, detail=None):
        size = self.px
        dark = canvas[:size(151)]
        shade = np.linspace(0.62, 0, len(dark))[:, None, None]
        dark[:] = dark * (1 - shade) + np.asarray(BACKGROUND) * shade
        cv2.rectangle(canvas, (size(43), size(44)), (size(58), size(47)), PALETTE[1], -1)
        text(canvas, "CSMapping", (size(70), size(35)), size(23), bold=True)
        text(canvas, stage, (size(43), size(73)), size(43), bold=True)
        if detail:
            text(canvas, detail, (size(45), size(130)), size(20), MUTED)

    def footer(self, canvas, section):
        size = self.px
        height = canvas.shape[0]
        foot = canvas[height - size(68):]
        shade = np.linspace(0, .83, len(foot))[:, None, None]
        foot[:] = foot * (1 - shade) + np.asarray(BACKGROUND) * shade
        y = height - size(38)
        x = size(44)
        for color, name, advance in zip(PALETTE, ("Crosswalk", "Lane divider", "Road boundary"), (152, 180, 0), strict=True):
            cv2.line(canvas, (x, y + size(7)), (x + size(22), y + size(7)), color, max(1, size(3)), cv2.LINE_AA)
            text(canvas, name, (x + size(33), y), size(17), INK)
            x += size(advance)
        text(canvas, section, (self.width - size(352), y), size(18), MUTED)

    @lru_cache(maxsize=32)
    def rgb(self, filename, original_w, original_h):
        image = cv2.imread(str(self.raw_root / filename), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(self.raw_root / filename)
        if image.shape[:2] != (original_h, original_w):
            raise ValueError(f"Image size differs from metadata for {filename}")
        target_w = 560
        image = cv2.resize(image, (target_w, round(original_h * target_w / original_w)), interpolation=cv2.INTER_AREA)
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    def new_canvas(self, width=None):
        canvas = np.empty((self.height, width or self.width, 3), dtype=np.uint8)
        canvas[:] = BACKGROUND
        return canvas

    @lru_cache(maxsize=8)
    def local_texture(self, name, index):
        counts = self.frames[name][index]
        return surface_texture(observed_foreground(counts), coverage=counts[-1] > 0)

    def image_time(self, name, progress):
        times = self.times[name]
        instant = round(mix(times[0], times[-1], progress))
        camera = nearest_record(self.sensors[name]["CAM_FRONT"], self.camera_times[name], instant)
        lidar = nearest_record(self.sensors[name]["LIDAR_TOP"], self.lidar_times[name], camera["timestamp"])
        index = max(0, np.searchsorted(times, instant, side="right") - 1)
        record = {
            "scene": name, "source_playback_timestamp_us": instant,
            "detector_local_id": int(self.ids[name][index]), "detector_lidar_timestamp_us": int(times[index]),
            "detector_lidar_to_world": self.poses[name][index].tolist(),
            "cam_front_sample_token": camera["sample_token"], "cam_front_token": camera["token"],
            "cam_front_filename": camera["filename"], "cam_front_timestamp_us": camera["timestamp"],
            "nearest_lidar_token": lidar["token"], "nearest_lidar_timestamp_us": lidar["timestamp"],
            "nearest_lidar_filename": lidar["filename"],
        }
        return instant, index, camera, record

    def interpolated_ego(self, name, instant):
        times = self.camera_times[name]
        transforms = self.ego_poses[name]
        xyz = np.array([np.interp(instant, times, transforms[:, dim, 3]) for dim in range(3)])
        heading = np.array([np.interp(instant, times, transforms[:, dim, 0]) for dim in range(2)])
        return xyz, heading

    def split_camera(self, lane, xyz, heading, progress, alignment):
        size = self.px
        width = self.width // 2
        # A small arc keeps the slow first drive readable while following its actual ego pose.
        follow_eye, follow_target = follow_pose(xyz, heading, distance=31, offset=mix(4, 8, progress),
                                               altitude=20, look_ahead=10)
        eye = mix(follow_eye, self.shared_eye, alignment)
        target = mix(follow_target, self.shared_target, alignment)
        view = Camera.look_at(eye, target, width, self.height, fov_degrees=mix(47, 42, alignment))
        # At the handoff each clipped view uses precisely the same full-frame projection.
        shift = size(123) + (1 - 2 * lane) * width / 2
        return ShiftedCamera(view, (mix(-size(50), shift, alignment), mix(size(42), size(22), alignment)))

    def split(self, progress, alignment=0):
        size = self.px
        total = self.new_canvas()
        width = self.width // 2
        records = []
        for lane, (name, route_color) in enumerate(zip(self.opening, (DRIVE_A, DRIVE_B), strict=True)):
            panel = self.new_canvas(width)
            instant, index, record, receipt = self.image_time(name, progress)
            records.append(receipt)
            xyz, heading = self.interpolated_ego(name, instant)
            camera = self.split_camera(lane, xyz, heading, progress, alignment)
            count = np.searchsorted(self.cloud_times[name], receipt["nearest_lidar_timestamp_us"], side="right")
            cloud_transition = ease((alignment - .32) / .58)
            _cloud(panel, camera, self.point_clouds[name][:count], scale=self.scale, opacity=1-cloud_transition)
            _cloud(panel, camera, self.cloud, scale=self.scale, opacity=cloud_transition)
            capture_ego = record["ego_to_world"][:3, 3]
            receipt["virtual_follow_ego_world_xyz_m"] = xyz.tolist()
            receipt["capture_ego_world_xyz_m"] = capture_ego.tolist()
            receipt["accumulated_lidar_voxels"] = int(count)
            own = self.local_texture(name, index)
            project_surface(panel, camera, own, self.center, opacity=1 - ease((alignment - .67) / .33))
            project_surface(panel, camera, self.joined, self.center, opacity=ease((alignment - .67) / .33))
            stop = np.searchsorted(self.times[name], record["timestamp"], side="right")
            path = self.poses[name][:stop, :3, 3].copy()
            path[:, 2] = .22
            path_with_endpoint(panel, camera, np.vstack([path, np.r_[capture_ego[:2], .22]]), route_color,
                               self.scale, active=True)
            if alignment > .67:
                other = self.opening[1-lane]
                other_path = self.poses[other][:, :3, 3].copy()
                other_path[:, 2] = .22
                color = blend_color(BACKGROUND, (DRIVE_A, DRIVE_B)[1-lane], ease((alignment - .67) / .33))
                path_with_endpoint(panel, camera, other_path, color, self.scale, active=True)
            camera_fade = 1 - ease((alignment - .48) / .36)
            receipt["camera_overlay_opacity"] = float(camera_fade)
            if camera_fade > 0:
                with_camera = panel if camera_fade == 1 else panel.copy()
                rgb = self.rgb(record["filename"], record["width"], record["height"])
                factors = (rgb.shape[1] / record["width"], rgb.shape[0] / record["height"], 1)
                intrinsics = np.diag(factors) @ record["intrinsics"]
                frustum(with_camera, camera, rgb, record["sensor_to_world"], intrinsics, depth=5.4)
                inset_w = size(320)
                inset_h = round(inset_w * record["height"] / record["width"])
                image_inset(with_camera, rgb, (width - inset_w - size(28), size(168), inset_w, inset_h), "FRONT CAMERA")
                if camera_fade < 1:
                    cv2.addWeighted(panel, 1 - camera_fade, with_camera, camera_fade, 0, dst=panel)
            if alignment < .94:
                label_y = self.height - size(124)
                label_alpha = 1 - ease((alignment - .6) / .34)
                text(panel, name, (size(43), label_y), size(29), blend_color(BACKGROUND, route_color, label_alpha), bold=True)
                text(panel, "Local observations", (size(44), label_y + size(35)), size(21),
                     blend_color(BACKGROUND, MUTED, label_alpha))
            total[:, lane * width:(lane + 1) * width] = panel
        if alignment < .99:
            line_color = blend_color(BACKGROUND, (149, 184, 205), 1 - alignment)
            cv2.line(total, (width, 0), (width, self.height - 1), line_color, max(1, size(2)), cv2.LINE_AA)
        self.title(total, "Two drives, one intersection", detail=self.location_label)
        self.footer(total, "MULTI-DRIVE SEMANTIC MAPPING")
        return total, records

    @property
    def location_label(self):
        return f"{self.inputs['location'].replace('-', ' ').title()}  /  nuScenes Region {self.inputs['region']}"

    def shared_camera(self, lift):
        eye = mix(self.shared_eye, self.fixed_eye, lift)
        target = mix(self.shared_target, self.fixed_target, lift)
        # The view trades the driving-up vector for geographic north near the zenith.
        north_weight = ease((lift - .12) / .88)
        up = mix(np.array([0.0, 0.0, 1.0]), self.overhead_up, north_weight)
        view = Camera.look_at(eye, target, self.width, self.height, fov_degrees=42, up=up)
        return ShiftedCamera(view, (self.px(123), self.px(22)))

    @lru_cache(maxsize=7)
    def accumulated_texture(self, route, frame):
        name = self.order[route]
        counts = self.prefix[route] + self.frames[name][frame]
        return surface_texture(observed_foreground(counts), coverage=counts[-1] > 0), int((counts[-1] > 0).sum())

    def world_base(self, camera, texture, *, static=False):
        canvas = self.new_canvas()
        if static:
            canvas[:] = self.fixed_background()
        else:
            _cloud(canvas, camera, self.cloud, scale=self.scale)
        project_surface(canvas, camera, texture, self.center)
        return canvas

    @lru_cache(maxsize=1)
    def fixed_background(self):
        canvas = self.new_canvas()
        _cloud(canvas, self.shared_camera(1.0), self.cloud, scale=self.scale)
        return canvas

    def route(self, canvas, camera, index, stop, color, *, current=False):
        coordinates = self.poses[self.order[index]][:stop, :3, 3].copy()
        coordinates[:, 2] = .24
        path_with_endpoint(canvas, camera, coordinates, color, self.scale, dot=current, active=current)

    def scale_bar(self, canvas, camera):
        size = self.px
        sample = np.array([self.fixed_target, self.fixed_target + [20.0, 0.0, 0.0]])
        pixels, _ = camera.project(sample)
        distance = round(np.linalg.norm(pixels[1] - pixels[0]))
        x, y = size(49), self.height - size(143)
        cv2.line(canvas, (x, y), (x + distance, y), MUTED, max(1, size(2)), cv2.LINE_AA)
        for tick in (x, x + distance):
            cv2.line(canvas, (tick, y - size(5)), (tick, y + size(5)), MUTED, 1, cv2.LINE_AA)
        text(canvas, "20 m", (x, y + size(13)), size(19), MUTED)

    def registration(self):
        points = np.asarray([np.r_[self.center + [x, y], .08] for x in (-50, 0, 50) for y in (-50, 0, 50)])
        report = {}
        shared, _ = self.shared_camera(0.0).project(points)
        for lane, name in enumerate(self.opening):
            xyz, heading = self.interpolated_ego(name, self.times[name][-1])
            panel = self.split_camera(lane, xyz, heading, 1.0, 1.0)
            xy, _ = panel.project(points)
            xy[:, 0] += lane * self.width // 2
            report[name] = float(np.max(np.linalg.norm(xy - shared, axis=1)))
        if max(report.values()) > 1e-8:
            raise ValueError(f"Split/world camera registration drift: {report}")
        return report

    def gathering(self, tick):
        size = self.px
        join_only = tick < MERGE_END + 2.0
        lift = ease((tick - MERGE_END) / 5.5)
        camera = self.shared_camera(lift)
        if join_only:
            index, stop = 1, len(self.frames[self.order[1]])
            cover = int((self.prefix[2][-1] > 0).sum())
            texture = self.joined
        else:
            count = len(self.order) - 2
            unit = np.clip((tick - (MERGE_END + 2.0)) / (COVER_END - MERGE_END - 3.2), 0, .999999) * count
            index = 2 + int(unit)
            stop = min(len(self.frames[self.order[index]]), 1 + int((unit % 1) * len(self.frames[self.order[index]])))
            texture, cover = self.accumulated_texture(index, stop - 1)
        canvas = self.world_base(camera, texture, static=lift == 1)
        for route in range(index + 1):
            rgba = (DRIVE_A, DRIVE_B)[route] if route < 2 else SECONDARY
            active = route == index and not join_only
            color = TRACE if active else rgba
            self.route(canvas, camera, route, stop if route == index else len(self.frames[self.order[route]]),
                       color, current=join_only or active)
        if join_only:
            self.title(canvas, "Registered in world coordinates", detail=self.location_label)
            for line_index, (label, color) in enumerate(zip((self.opening[0], "Overlapping observations", self.opening[1]),
                                                        (DRIVE_A, OVERLAP, DRIVE_B), strict=True)):
                y = size(430 + 48 * line_index)
                cv2.rectangle(canvas, (size(45), y), (size(63), y + size(17)), color, -1)
                text(canvas, label, (size(79), y - size(2)), size(21), color)
        else:
            self.title(canvas, "Observations accumulate", detail=self.location_label)
            text(canvas, f"{index + 1:02d} / {len(self.order):02d}", (size(45), size(377)), size(70), INK, bold=True)
            text(canvas, "Drives aligned", (size(48), size(459)), size(22), MUTED)
            text(canvas, self.order[index], (size(48), size(499)), size(26), TRACE, bold=True)
            text(canvas, f"{cover / 65536:.0%} observed  ·  {self.frame_counts[index] + stop} frames",
                 (size(48), size(549)), size(19), MUTED)
        if lift == 1:
            self.scale_bar(canvas, camera)
        self.footer(canvas, "REGISTERED OBSERVATIONS")
        return canvas, {"stage": "aligned" if join_only else "accumulation", "drive": self.order[index],
                        "drive_prefix_frames": int(stop), "drives_visible": index + 1,
                        "observations_visible": int(self.frame_counts[index] + stop)}

    def full_iou(self, semantic):
        gt = self.algorithm["gt_map"].astype(bool)
        semantic = semantic.astype(bool)
        hits = (semantic & gt).sum(axis=(1, 2))
        union = (semantic | gt).sum(axis=(1, 2))
        return float(np.mean(np.divide(hits, union, out=np.zeros(3), where=union > 0)))

    @lru_cache(maxsize=8)
    def fixed_map(self, name, snapshot=-1):
        probability = self.optimization[snapshot] if name == "optimization" else self.algorithm[name]
        semantic = probability > self.threshold
        return self.world_base(self.shared_camera(1.0), surface_texture(semantic), static=True)

    def optimization_card(self, canvas, stage, iteration=None):
        size = self.px
        text(canvas, stage, (size(45), size(410)), size(30), bold=True)
        if iteration is not None:
            text(canvas, f"{iteration:02d} / 60", (size(45), size(458)), size(59), bold=True)
            status = "Optimizer updates"
            end = size(45) + round(size(215) * iteration / 60)
            cv2.line(canvas, (size(45), size(577)), (size(260), size(577)), (56, 75, 90), max(1, size(3)))
            cv2.line(canvas, (size(45), size(577)), (end, size(577)), PALETTE[1], max(1, size(3)))
            text(canvas, status, (size(47), size(534)), size(19), MUTED)

    def optimize(self, tick):
        size = self.px
        if tick < INIT_END:
            name, label, row = "initial_map", "Vector initialization", -1
        elif tick < INV_END:
            name, label, row = "inversion_map", "Latent inversion", -1
        elif tick < OPT_END and len(self.optimization_steps):
            name, label = "optimization", "Latent optimization"
            row = min(int((tick - INV_END) / (OPT_END - INV_END) * len(self.optimization_steps)),
                      len(self.optimization_steps) - 1)
        elif tick < OPT_END:
            name, label, row = "inversion_map", "Preview · awaiting replay", -1
        else:
            name, label, row = "optimized_map", "Optimized semantic map", -1
        canvas = self.fixed_map(name, row).copy()
        step = int(self.optimization_steps[row]) if row >= 0 else None
        if tick >= FINAL_END:
            self.compare(canvas, tick)
            name = "optimized_vs_full_gt"
        else:
            header = "Refining the semantic raster" if tick < OPT_END else "Crowdsourced semantic map"
            self.title(canvas, header, detail=self.location_label)
            self.optimization_card(canvas, label, step)
            if name in self.map_scores:
                text(canvas, f"{self.map_scores[name]:.2%}", (size(45), size(465)), size(58), PALETTE[1], bold=True)
                text(canvas, "Full mIoU", (size(48), size(540)), size(21), MUTED)
        self.scale_bar(canvas, self.shared_camera(1.0))
        self.footer(canvas, "100 M × 100 M EVALUATION REGION")
        return canvas, {"stage": name, "completed_optimizer_step": step, "map_threshold": self.threshold}

    def compare(self, canvas, tick):
        size = self.px
        camera = self.shared_camera(1.0)
        frame, _ = camera.project(np.array([np.r_[self.center + [-50, 0], .08], np.r_[self.center + [50, 0], .08]]))
        left, right = (round(point[0]) for point in frame)
        _, rows = camera.project(np.array([self.fixed_target]))
        center_y = self.height / 2 + size(22)
        map_half_h = camera.camera.focal / rows[0] * 50
        divider = round(mix(right, (left + right) / 2, ease((tick - FINAL_END) / 2.4)))
        gt = self.fixed_map("gt_map")
        canvas[:, divider:] = gt[:, divider:]
        if tick > FINAL_END + .2:
            cv2.line(canvas, (divider, round(center_y - map_half_h)), (divider, round(center_y + map_half_h)),
                     INK, max(1, size(2)), cv2.LINE_AA)
            cv2.circle(canvas, (divider, round(center_y + map_half_h / 1.6)), size(8), INK, -1, cv2.LINE_AA)
        y = round(center_y - map_half_h - size(31))
        text(canvas, "Optimized", (left + size(4), y), size(20), PALETTE[1], bold=True)
        text(canvas, "Full GT", (right - size(93), y), size(20), INK, bold=True)
        self.title(canvas, "Full-map comparison", detail=self.location_label)
        initial, final = (self.map_scores[name] for name in ("initial_map", "optimized_map"))
        text(canvas, f"{initial:.2%}", (size(45), size(390)), size(43), MUTED, bold=True)
        text(canvas, "Initial Full mIoU", (size(47), size(443)), size(19), MUTED)
        text(canvas, f"{final:.2%}", (size(45), size(492)), size(61), PALETTE[1], bold=True)
        text(canvas, "Optimized Full mIoU", (size(48), size(570)), size(19), INK)

    def frame(self, tick):
        if tick < FOLLOW_END:
            canvas, records = self.split(tick / FOLLOW_END)
            return canvas, {"stage": "split", "frames": records}
        if tick < MERGE_END:
            canvas, records = self.split(1.0, ease((tick - FOLLOW_END) / (MERGE_END - FOLLOW_END)))
            return canvas, {"stage": "merge", "frames": records}
        if tick < COVER_END:
            return self.gathering(tick)
        return self.optimize(tick)


def render(args):
    cv2.setNumThreads(2)
    opening = Replay(args.assets, args.raw_nuscenes_root, args.replay, args.width, args.height, preview=args.preview)
    frames = round(args.fps * END)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    map_path = args.output.with_suffix(".frames.jsonl")
    report_path = args.output.with_suffix(".verify.json")
    try:
        with tempfile.TemporaryDirectory(prefix=".crowd-render-", dir=args.output.parent) as staging:
            staged_video = Path(staging) / args.output.name
            staged_mapping = Path(staging) / map_path.name
            staged_report = Path(staging) / report_path.name
            with VideoWriter(staged_video, args.width, args.height, args.fps) as video, staged_mapping.open("w") as receipt:
                for frame in range(frames):
                    tick = frame / args.fps
                    canvas, info = opening.frame(tick)
                    video.write(canvas)
                    receipt.write(json.dumps({"video_frame": frame, "video_time_s": tick, **info}) + "\n")
                    if frame % (args.fps * 5) == 0:
                        print(f"{frame}/{frames} {info['stage']}", flush=True)
            report = verify_video(staged_video, args.width, args.height, args.fps, frames=frames)
            report.update({"region": opening.inputs["region"], "replay": str(args.replay),
                           "replay_sha256": content_digest(args.replay), "preview": args.preview,
                           "iteration_steps": opening.optimization_steps.tolist(), "frame_mapping": str(map_path),
                           "maximum_split_world_registration_error_px": opening.registration(),
                           "initial_full_miou": opening.map_scores["initial_map"],
                           "optimized_full_miou": opening.map_scores["optimized_map"]})
            staged_report.write_text(json.dumps(report, indent=2) + "\n")
            staged_mapping.replace(map_path)
            staged_report.replace(report_path)
            staged_video.replace(args.output)
    finally:
        opening.data.close()
    print(json.dumps(report, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    calls = parser.add_subparsers(dest="action", required=True)
    collect = calls.add_parser("export", help="Export calibrated data and independent session rasters")
    collect.add_argument("--data-root", type=Path, required=True)
    collect.add_argument("--raw-nuscenes-root", type=Path, required=True)
    collect.add_argument("--region-id", default="008")
    collect.add_argument("--opening", nargs=2, default=("scene-0546", "scene-0558"))
    collect.add_argument("--output", type=Path, required=True)
    collect.add_argument("--reference", type=Path)
    collect.add_argument("--sensor-cache", type=Path)
    collect.add_argument("--archived-observations", type=Path, help="Trusted paper-prefix pickle directory, if available")
    shoot = calls.add_parser("render", help="Render from an export and an eval replay")
    shoot.add_argument("--assets", type=Path, required=True)
    shoot.add_argument("--raw-nuscenes-root", type=Path, required=True)
    shoot.add_argument("--replay", type=Path, required=True)
    shoot.add_argument("--output", type=Path, required=True)
    shoot.add_argument("--width", type=int, default=1920)
    shoot.add_argument("--height", type=int, default=1080)
    shoot.add_argument("--fps", type=int, default=30)
    shoot.add_argument("--preview", action="store_true", help="Allow an eval result without intermediate snapshots")
    args = parser.parse_args()
    if args.action == "export":
        export(args.data_root, args.raw_nuscenes_root, args.region_id, args.opening, args.output,
               reference=args.reference, sensor_cache=args.sensor_cache, archive=args.archived_observations)
    else:
        render(args)


if __name__ == "__main__":
    main()
