"""Re-render the Region 008 film as a full-canvas white 3D scene."""

import argparse
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path
import tempfile

import cv2
import h5py
import numpy as np

from csmapping.demo.common import Camera, VideoWriter, follow_pose, trajectory, verify_video
from csmapping.demo.crowd_data import content_digest, observed_foreground
from csmapping.demo.nuscenes import load_scene_sensors, nearest_record, read_scene_sensors
from .mesh import StaticMesh
from .overlay import INK, PALETTE, WHITE, caption, overlay_image, semantic_key


CUT_END = 6.5
JOIN_END = 11.0
MORE_END = 28.0  # about one second per additional drive
INITIAL_END = 31.0
INVERSION_END = 32.5
STEPS_END = 36.5  # every optimizer step, two video frames each at 30 fps
COMPARE_START = 38.5
DURATION = 44.5
TRACES = ((226, 132, 24), (0, 152, 170))
OLD_TRACE = (118, 130, 128)
ACTIVE_TRACE = (142, 68, 173)


def ease(value):
    t = np.clip(value, 0, 1)
    return t * t * (3 - 2 * t)


def mix(start, end, amount):
    return (1 - amount) * np.asarray(start) + amount * np.asarray(end)


def tone(rgb, alpha=1.0):
    return tuple(map(int, np.rint(mix(WHITE, rgb, alpha))))


@dataclass
class View:
    camera: Camera
    offset: tuple[float, float]

    @property
    def width(self):
        return self.camera.width

    @property
    def height(self):
        return self.camera.height

    def project(self, xyz):
        points, depth = self.camera.project(xyz)
        return points + self.offset, depth


class Film:
    def __init__(self, args, surface):
        self.args = args
        self.surface = surface
        self.width, self.height = args.width, args.height
        self.scale = self.height / 1080
        self.pair_info = json.loads((args.pair / "lead-cut.json").read_text())
        self.sensors = read_scene_sensors(args.pair / "sensors.json")
        self.opening = tuple(self.pair_info["per_drive"])
        self.camera_times = {n: np.array([r["timestamp"] for r in self.sensors[n]["CAM_FRONT"]]) for n in self.opening}
        self.lidar_times = {n: np.array([r["timestamp"] for r in self.sensors[n]["LIDAR_TOP"]]) for n in self.opening}
        self.capture_ego = {n: np.array([r["ego_to_world"] for r in self.sensors[n]["CAM_FRONT"]]) for n in self.opening}
        self.anchor_ticks = [r["playback_time_s"] for r in self.pair_info["canonical_anchor_pairs"]]
        self.anchor_capture = {n: [r["sources"][i]["camera_timestamp_us"] for r in self.pair_info["canonical_anchor_pairs"]]
                               for i, n in enumerate(self.opening)}
        self.data = h5py.File(args.observations, "r")
        self.center = self.data["center"][:]
        original = json.loads(args.observation_manifest.read_text())
        self.order = list(self.opening) + [name for name in original["canonical_order"] if name not in self.opening]
        self.poses = {n: self.data[n]["poses"][:] for n in self.order}
        self.times = {n: self.data[n]["timestamps"][:] for n in self.order}
        self.ids = {n: self.data[n]["local_ids"][:] for n in self.order}
        self.tracks = {n: self.road(self.poses[n][:, :2, 3], .11) for n in self.order}
        # Front-camera keyframes of every drive, for the camera wedge and image shown while it joins.
        self.drive_cameras = {n: s["CAM_FRONT"] for n, s in load_scene_sensors(
            args.raw, self.order, sweeps=False, channels=("CAM_FRONT",)).items()}
        self.drive_camera_times = {n: np.array([r["timestamp"] for r in stream]) for n, stream in self.drive_cameras.items()}
        self.cumulative = [np.zeros((5, 256, 256), np.uint16)]
        self.starts = [0]
        for name in self.order:
            self.cumulative.append(self.cumulative[-1] + self.data[name]["cumulative"][-1])
            self.starts.append(self.starts[-1] + len(self.ids[name]))
        if not np.array_equal(self.cumulative[-1], self.data["total"][:]) or not original["final_observation_exact"]:
            raise ValueError("Region observation counts differ from the validated archival input")
        with np.load(args.replay) as replay:
            self.maps = {key: replay[key] for key in replay.files}
        self.steps = self.maps["iteration_steps"]
        self.snapshots = self.maps["iteration_maps"]
        if not (self.steps[-1] == 60 and np.array_equal(self.snapshots[-1] > .5, self.maps["optimized_map"])
                and np.array_equal(self.data["gt_map"][:], self.maps["gt_map"]) and
                np.array_equal(observed_foreground(self.cumulative[-1]), self.maps["supervised_map"])):
            raise ValueError("The 60-step replay, GT and accumulated Region 008 observations differ")
        self.cell_size = 100 / 256
        indices = np.indices((256, 256)).reshape(2, -1).T
        cell_xy = self.center - 50 + (indices + .5) * self.cell_size
        self.world_cells = self.road(cell_xy, .09)
        self.cell_corners = self.world_cells[:, None] + np.pad(
            np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * self.cell_size / 2, ((0, 0), (0, 1)),
        )
        # Roll the fixed overhead view to fit both diagonal approaches across 16:9.
        angle = np.deg2rad(40)
        self.up = np.array([-np.sin(angle), np.cos(angle), 0.0])
        self.over_target = np.r_[self.center, .0] - 12 * self.up
        self.over_eye = self.over_target + [0.0, 0.0, 134.0]
        self.join_target = np.r_[self.center + [-12.0, -27.5], .1]
        self.join_eye = self.join_target + [-41.0, -54.0, 85.0]
        self.joined_counts = self.cumulative[2]

    def px(self, amount):
        return round(self.scale * amount)

    def road(self, xy, clearance):
        return np.column_stack([xy, self.surface.height_at(xy) + clearance])

    def blank(self, width=None):
        return np.full((self.height, width or self.width, 3), WHITE, np.uint8)

    def caption(self, canvas, stage, subtitle=None, *, alpha=1.0):
        caption(canvas, stage, (self.px(45), self.px(46)), self.px(46), bold=True, alpha=alpha)
        if subtitle:
            caption(canvas, subtitle, (self.px(47), self.px(104)), self.px(23), color=(70, 82, 81), alpha=alpha)

    def key(self, canvas):
        semantic_key(canvas, (self.px(48), self.height - self.px(59)), scale=self.scale)

    def drive_frame(self, name, tick):
        capture_time = int(np.interp(tick, self.anchor_ticks, self.anchor_capture[name]))
        frames = self.sensors[name]["CAM_FRONT"]
        cam = nearest_record(frames, self.camera_times[name], capture_time)
        lidar = nearest_record(self.sensors[name]["LIDAR_TOP"], self.lidar_times[name], cam["timestamp"])
        frame = int(np.searchsorted(self.times[name], cam["timestamp"], side="right") - 1)
        index = max(0, min(frame, len(self.ids[name]) - 1))
        if tick >= CUT_END:
            # The end anchor is the verified detector keyframe even when RGB arrived slightly earlier.
            last_key = self.pair_info["per_drive"][name]["canonical_keyframes"][-1]
            index = int(np.searchsorted(self.ids[name], last_key))
        motions = self.capture_ego[name]
        time = self.camera_times[name]
        xyz = np.array([np.interp(capture_time, time, motions[:, j, 3]) for j in range(3)])
        heading = np.array([np.interp(capture_time, time, motions[:, j, 0]) for j in range(2)])
        return index, cam, lidar, xyz, heading

    @lru_cache(maxsize=12)
    def image(self, relative_path):
        image = cv2.imread(str(self.args.raw / relative_path), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(self.args.raw / relative_path)
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    def panel_camera(self, side, xyz, heading, alignment):
        width = self.width // 2
        start_eye, start_target = follow_pose(xyz, heading, distance=24, offset=7, altitude=15,
                                              look_ahead=11)
        eye = mix(start_eye, self.join_eye, alignment)
        target = mix(start_target, self.join_target, alignment)
        view = Camera.look_at(eye, target, width, self.height, fov_degrees=float(mix(49, 46, alignment)))
        return View(view, (float(mix(0, width * (1 - 2 * side) / 2, alignment)),
                           float(mix(self.px(93), self.px(33), alignment))))

    def joined_camera(self, lift):
        up = mix([0, 0, 1], self.up, ease((lift - .20) / .8))
        view = Camera.look_at(mix(self.join_eye, self.over_eye, lift), mix(self.join_target, self.over_target, lift),
                              self.width, self.height, fov_degrees=float(mix(46, 42, lift)), up=up)
        return View(view, (0, float(mix(self.px(33), 0.0, lift))))

    def model(self, camera, *, fixed=False):
        if fixed:
            back, depth = self.fixed_mesh()
            return back.copy(), depth
        canvas = self.blank(camera.width)
        depth = self.surface.draw(canvas, camera, strength=1.0)
        return canvas, depth

    @lru_cache(maxsize=1)
    def fixed_mesh(self):
        canvas = self.blank()
        depth = self.surface.draw(canvas, self.joined_camera(1.0), strength=.88)
        return canvas, depth

    def paint_semantics(self, canvas, camera, depth, mask, *, alpha=1.0):
        if alpha <= .01:
            return
        raster_layer = canvas if alpha >= .99 else canvas.copy()
        for category, rgb in enumerate(PALETTE):
            cells = np.flatnonzero(mask[category])
            centers, dz = camera.project(self.world_cells[cells])
            x, y = np.rint(np.clip(centers, -32000, 32000)).astype(np.int32).T
            front = (dz > .25) & (x >= 0) & (x < camera.width) & (y >= 0) & (y < camera.height)
            pixels = np.flatnonzero(front)
            if depth is not None:
                pixels = pixels[dz[pixels] <= depth[y[pixels], x[pixels]] + .36]
            cells = cells[pixels]
            if len(cells) == 0:
                continue
            corners, _ = camera.project(self.cell_corners[cells].reshape(-1, 3))
            grid = np.rint(np.clip(corners, -30000, 30000)).astype(np.int32).reshape(-1, 4, 2)
            for polygon in grid:
                cv2.fillConvexPoly(raster_layer, polygon, rgb, cv2.LINE_8)
        if alpha < .99:
            cv2.addWeighted(canvas, 1-alpha, raster_layer, alpha, 0, dst=canvas)

    def route(self, canvas, camera, path, color, *, focus=False, alpha=1.0):
        if alpha <= .01 or len(path) == 0:
            return
        trajectory(canvas, camera, path, tone(WHITE), width=self.px(6 if focus else 4))
        trajectory(canvas, camera, path, tone(color, alpha), width=self.px(3 if focus else 2))
        if focus:
            xy, z = camera.project(path[-1:])
            x, y = np.rint(xy[0]).astype(int)
            if z[0] > .25 and 0 <= x < camera.width and 0 <= y < camera.height:
                cv2.circle(canvas, (int(x), int(y)), max(2, self.px(7)), WHITE, -1, cv2.LINE_AA)
                cv2.circle(canvas, (int(x), int(y)), max(1, self.px(4)), tone(color, alpha), -1, cv2.LINE_AA)

    def frustum(self, canvas, camera, image, record, color, alpha):
        if alpha < .02:
            return
        h, w = image.shape[:2]
        corners = np.array([[0, 0], [w-1, 0], [w-1, h-1], [0, h-1]], np.float32)
        rays = np.c_[corners, np.ones(4)] @ np.linalg.inv(record["intrinsics"]).T
        pose = record["sensor_to_world"]
        xyz = (4.1 * rays) @ pose[:3, :3].T + pose[:3, 3]
        xy, z = camera.project(np.vstack([xyz, pose[:3, 3]]))
        if (z < .25).any():
            return
        lo = np.maximum(np.floor(xy[:4].min(0)), 0).astype(int)
        hi = np.minimum(np.ceil(xy[:4].max(0)) + 1, [camera.width, camera.height]).astype(int)
        if (hi <= lo).any():
            return
        transform = cv2.getPerspectiveTransform(corners, (xy[:4] - lo).astype(np.float32))
        patch = canvas[lo[1]:hi[1], lo[0]:hi[0]]
        warped = cv2.warpPerspective(image, transform, tuple(map(int, hi - lo)), dst=patch.copy(),
                                     borderMode=cv2.BORDER_TRANSPARENT)
        cv2.addWeighted(patch, 1-alpha, warped, alpha, 0, dst=patch)
        plane = np.rint(xy[:4]).astype(np.int32)
        outline = tone(color, alpha)
        cv2.polylines(canvas, [plane], True, outline, max(1, self.px(2)), cv2.LINE_AA)
        origin = tuple(np.rint(xy[-1]).astype(int))
        for p in plane:
            cv2.line(canvas, origin, tuple(p), outline, 1, cv2.LINE_AA)

    def camera_wedge(self, canvas, camera, record, color, *, reach=20.0):
        """Draw the horizontal field of view of a front camera as a ground triangle."""
        h, w = record["height"], record["width"]
        edges = np.array([[0, h / 2, 1], [w - 1, h / 2, 1]]) @ np.linalg.inv(record["intrinsics"]).T
        pose = record["sensor_to_world"]
        directions = edges @ pose[:3, :3].T
        directions[:, 2] = 0
        directions /= np.linalg.norm(directions, axis=1, keepdims=True)
        origin = pose[:2, 3]
        ground = self.road(np.vstack([origin, origin + reach * directions[:, :2]]), .14)
        xy, z = camera.project(ground)
        if (z < .25).any():
            return None
        polygon = np.rint(xy).astype(np.int32)
        layer = canvas.copy()
        cv2.fillConvexPoly(layer, polygon, color, cv2.LINE_AA)
        cv2.addWeighted(canvas, .72, layer, .28, 0, dst=canvas)
        cv2.polylines(canvas, [polygon], True, color, max(1, self.px(2)), cv2.LINE_AA)
        cv2.circle(canvas, tuple(polygon[0]), max(2, self.px(7)), WHITE, -1, cv2.LINE_AA)
        cv2.circle(canvas, tuple(polygon[0]), max(1, self.px(5)), color, -1, cv2.LINE_AA)
        return polygon[0]

    def camera_card(self, canvas, anchor, record, label, color):
        """Show the camera image of a drive next to its position, joined by a leader line."""
        raw = self.image(record["filename"])
        card_w = self.px(300)
        card_h = round(card_w * raw.shape[0] / raw.shape[1])
        gap = self.px(46)
        x = anchor[0] + gap if anchor[0] + gap + card_w < self.width - self.px(20) else anchor[0] - gap - card_w
        y = int(np.clip(anchor[1] - gap - card_h, self.px(130), self.height - card_h - self.px(110)))
        corner = (x if x > anchor[0] else x + card_w, y + card_h)
        cv2.line(canvas, tuple(map(int, anchor)), corner, color, max(1, self.px(2)), cv2.LINE_AA)
        overlay_image(canvas, raw, (x, y, card_w, card_h), alpha=1.0)
        cv2.rectangle(canvas, (x - 1, y - 1), (x + card_w, y + card_h), color, max(1, self.px(3)), cv2.LINE_AA)
        caption(canvas, label, (x, y + card_h + self.px(10)), self.px(22), color=color, bold=True)

    @lru_cache(maxsize=24)
    def local_map(self, name, index):
        return observed_foreground(self.data[name]["cumulative"][index])

    def split(self, tick):
        playback = min(tick, CUT_END)
        alignment = ease((tick - 6.1) / (JOIN_END - 6.1))
        camera_alpha = 1 - ease((alignment - .22) / .56)
        union_alpha = ease((alignment - .64) / .36)
        canvas = self.blank()
        records = []
        width = self.width // 2
        frames = [self.drive_frame(name, playback) for name in self.opening]
        both = np.sum([self.data[name]["cumulative"][rec[0]] for name, rec in zip(self.opening, frames, strict=True)],
                      axis=0, dtype=np.uint16) if union_alpha > .01 else None
        for lane, (name, rec, color) in enumerate(zip(self.opening, frames, TRACES, strict=True)):
            index, image_record, lidar, xyz, heading = rec
            camera = self.panel_camera(lane, xyz, heading, alignment)
            panel, depth = self.model(camera)
            self.paint_semantics(panel, camera, depth, self.local_map(name, index), alpha=1-union_alpha)
            if both is not None:
                self.paint_semantics(panel, camera, depth, observed_foreground(both), alpha=union_alpha)
            for j, (route_name, frame_data) in enumerate(zip(self.opening, frames, strict=True)):
                frame_index, route_camera, _, _, _ = frame_data
                route_alpha = 1.0 if j == lane else union_alpha
                if route_alpha <= .01:
                    continue
                if alignment >= .99:
                    active = self.tracks[route_name][:frame_index+1]
                else:
                    cpose = route_camera["ego_to_world"][:2, 3]
                    end = self.road(cpose[None], .15)
                    prefix = np.searchsorted(self.times[route_name], route_camera["timestamp"], side="right")
                    active = np.vstack([self.tracks[route_name][:prefix], end])
                self.route(panel, camera, active, TRACES[j], focus=j == lane and alignment < .99, alpha=route_alpha)
            if camera_alpha > .01:
                raw = self.image(image_record["filename"])
                self.frustum(panel, camera, raw, image_record, color, camera_alpha)
                shot_w = self.px(float(mix(471, 268, ease((alignment - .19) / .62))))
                shot_h = round(shot_w * raw.shape[0] / raw.shape[1])
                box = (width - shot_w - self.px(34), self.px(46), shot_w, shot_h)
                overlay_image(panel, raw, box, alpha=camera_alpha)
                caption(panel, name, (box[0], box[1]+box[3]+self.px(15)), self.px(22), color=color,
                        bold=True, alpha=camera_alpha)
            canvas[:, lane*width:(lane+1)*width] = panel
            records.append({"scene": name, "cam_front_filename": image_record["filename"],
                            "cam_front_token": image_record["token"], "cam_front_timestamp_us": image_record["timestamp"],
                            "ego_pose_token": image_record["ego_pose_token"], "calibrated_sensor_token": image_record["calibrated_sensor_token"],
                            "lidar_top_filename": lidar["filename"], "lidar_top_token": lidar["token"],
                            "lidar_top_timestamp_us": lidar["timestamp"], "archival_prefix_local_keyframe": int(self.ids[name][index]),
                            "archival_prefix_observations": index + 1, "rgb_overlay_opacity": float(camera_alpha)})
        if alignment < .98:
            cv2.line(canvas, (width, 0), (width, self.height-1), tone((75, 89, 88), (.42 * (1-alignment))),
                     max(1, self.px(2)), cv2.LINE_AA)
        self.caption(canvas, "Two drives", "Fargo Street · Boston")
        self.key(canvas)
        return canvas, {"stage": "duet" if tick < CUT_END else "registered_merge", "drives": records,
                        "registration_progress": float(alignment)}

    def gathering(self, tick):
        lift = ease((tick - JOIN_END) / 4.8)
        camera = self.joined_camera(lift)
        amount = np.clip((tick - (JOIN_END + 1.1)) / (MORE_END - JOIN_END - 2.0), 0.0, 0.999999)
        unit = amount * (len(self.order) - 2)
        if tick < JOIN_END + 1.1:
            # Complete the two real remaining prefixes after the split camera windows have cleared.
            f = ease((tick - JOIN_END) / 1.1)
            stop = []
            pair_prefix = []
            for name in self.opening:
                end_key = self.pair_info["per_drive"][name]["canonical_keyframes"][-1]
                last = int(np.searchsorted(self.ids[name], end_key))
                i = int(mix(last, len(self.ids[name])-1, f))
                stop.append(i + 1)
                pair_prefix.append(self.data[name]["cumulative"][i])
            counts = pair_prefix[0] + pair_prefix[1]
            route_last = 1
        else:
            route_last = 2 + int(unit)
            name = self.order[route_last]
            active_count = min(len(self.ids[name]), 1 + int((unit % 1) * len(self.ids[name])))
            stop = [len(self.ids[d]) for d in self.order[:route_last]] + [active_count]
            counts = self.cumulative[route_last] + self.data[name]["cumulative"][active_count - 1]
        canvas, depth = self.model(camera, fixed=lift == 1)
        self.paint_semantics(canvas, camera, depth, observed_foreground(counts))
        active = None
        for j, end in enumerate(stop):
            name = self.order[j]
            color = TRACES[j] if j < 2 else (ACTIVE_TRACE if j == route_last else OLD_TRACE)
            self.route(canvas, camera, self.tracks[name][:end], color, focus=j == route_last)
        if route_last >= 2:
            name = self.order[route_last]
            record = nearest_record(self.drive_cameras[name], self.drive_camera_times[name],
                                    int(self.times[name][stop[-1] - 1]))
            anchor = self.camera_wedge(canvas, camera, record, ACTIVE_TRACE)
            if anchor is not None:
                self.camera_card(canvas, anchor, record, name, ACTIVE_TRACE)
            active = {"scene": name, "cam_front_filename": record["filename"], "cam_front_token": record["token"],
                      "cam_front_timestamp_us": record["timestamp"]}
        self.caption(canvas, "Registered observations" if route_last < 2 else "New drives join",
                     "nuScenes · Boston" if route_last < 2 else f"Drive {route_last + 1} of {len(self.order)}")
        self.key(canvas)
        return canvas, {"stage": "regional_accumulation", "drives_visible": route_last+1, "active_scene": self.order[route_last],
                        "scene_prefix_observations": stop[-1], "observation_frames_visible": sum(stop),
                        "active_camera": active}

    @lru_cache(maxsize=12)
    def fixed_map(self, key, snapshot=-1):
        canvas, _ = self.model(self.joined_camera(1.0), fixed=True)
        state = self.snapshots[snapshot] if key == "step" else self.maps[key]
        # Overhead comparisons show every occupied cell at the same projection and threshold.
        self.paint_semantics(canvas, self.joined_camera(1.0), None, state > .5)
        return canvas

    def refine(self, tick):
        snapshot = -1
        if tick < INITIAL_END:
            key, label, subtitle = "initial_map", "Initial vector map", "Vector mapping of all detections"
        elif tick < INVERSION_END:
            key, label, subtitle = "inversion_map", "Diffusion inversion", "Vector map inverted into the prior"
        elif tick < STEPS_END:
            key, label = "step", "Latent optimization"
            snapshot = min(len(self.steps)-1, int((tick-INVERSION_END)/(STEPS_END-INVERSION_END)*len(self.steps)))
            subtitle = f"Step {int(self.steps[snapshot])} / 60"
        else:
            key, label, subtitle = "optimized_map", "Optimized map", "After 60 steps"
        canvas = self.fixed_map(key, snapshot).copy()
        if tick >= COMPARE_START:
            # A true same-camera wipe displays the entire GT on the same surface.
            gt = self.fixed_map("gt_map")
            mix_amount = ease((tick - COMPARE_START) / 2.55)
            divider = round(self.width * (1 - mix_amount))
            canvas[:, divider:] = gt[:, divider:]
            if 0 < divider < self.width:
                cv2.line(canvas, (divider, 0), (divider, self.height-1), tone((54, 61, 59), .47),
                         max(1, self.px(2)), cv2.LINE_AA)
                caption(canvas, "HD map", (self.width - self.px(188), self.px(48)),
                        self.px(34), bold=True)
            label = "HD map" if divider == 0 else "Optimized map"
            subtitle = "Ground truth" if divider == 0 else subtitle
            key = "gt_map" if divider == 0 else "optimized_gt_wipe"
        self.caption(canvas, label, subtitle)
        self.key(canvas)
        return canvas, {"stage": key, "completed_optimizer_step": int(self.steps[snapshot]) if snapshot >= 0 else None,
                        "semantic_threshold": .5}

    def visual(self, tick):
        if tick < JOIN_END:
            return self.split(tick)
        if tick < MORE_END:
            return self.gathering(tick)
        return self.refine(tick)

    def fixed_semantic_bounds(self):
        canvas = self.joined_camera(1)
        bounds = {}
        for name in ("initial_map", "optimized_map", "gt_map"):
            used = self.maps[name].astype(bool).any(0).ravel()
            xy, _ = canvas.project(self.cell_corners[used].reshape(-1, 3))
            minimum, maximum = xy.min(0), xy.max(0)
            if (minimum <= 0).any() or maximum[0] >= self.width or maximum[1] >= self.height:
                raise ValueError(f"Fixed view clips the {name} raster")
            bounds[name] = [minimum.tolist(), maximum.tolist()]
        return bounds

    def registration(self):
        world_anchor = self.road(np.asarray([self.center + [x, y] for x in (-45, 0, 45) for y in (-45, 0, 45)]), .09)
        shared, _ = self.joined_camera(0).project(world_anchor)
        max_error = []
        for lane, name in enumerate(self.opening):
            _, _, _, xyz, heading = self.drive_frame(name, CUT_END)
            panel, _ = self.panel_camera(lane, xyz, heading, 1.0).project(world_anchor)
            panel[:, 0] += lane * self.width // 2
            max_error.append(float(np.linalg.norm(panel - shared, axis=1).max()))
        if max(max_error) > 1e-8:
            raise ValueError(f"Split projection differs from the world view: {max_error}")
        return dict(zip(self.opening, max_error, strict=True))


def write(args):
    cv2.setNumThreads(2)

    surface = StaticMesh(args.mesh)
    shot = Film(args, surface)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    stage_rows = Counter()
    sync_limit = {name: 0.0 for name in shot.opening}
    try:
        if args.contact:
            frames = [cv2.cvtColor(shot.visual(t)[0], cv2.COLOR_RGB2BGR) for t in (1.2, 5.5, 8.6, 12.5, 15.1, 20, 26, 30, 33, 35, 37.5, 43)]
            grid = np.vstack([np.hstack(frames[i:i+4]) for i in range(0, len(frames), 4)])
            cv2.imwrite(str(args.contact), grid, [cv2.IMWRITE_JPEG_QUALITY, 91])
            return
        with tempfile.TemporaryDirectory(prefix=".crowd-white-", dir=args.output.parent) as directory:
            staging = Path(directory) / args.output.name
            frame_map = staging.with_suffix(".frames.jsonl")
            report_path = staging.with_suffix(".verify.json")
            with VideoWriter(staging, args.width, args.height, args.fps) as video, frame_map.open("w") as map_log:
                for i in range(round(args.fps * DURATION)):
                    tick = i / args.fps
                    canvas, state = shot.visual(tick)
                    stage_rows[state["stage"]] += 1
                    for drive in state.get("drives", ()):
                        if drive["rgb_overlay_opacity"] > .01:
                            this = abs(drive["cam_front_timestamp_us"]-drive["lidar_top_timestamp_us"]) / 1000
                            sync_limit[drive["scene"]] = max(sync_limit[drive["scene"]], this)
                    map_log.write(json.dumps({"output_frame": i, "video_time_s": tick, **state}) + "\n")
                    video.write(canvas)
                    if i % (args.fps * 5) == 0:
                        print(i, state["stage"], flush=True)
            report = verify_video(staging, args.width, args.height, args.fps, frames=round(args.fps * DURATION))
            report.update({"region": "008", "split_drives": list(shot.opening), "mesh": str(args.mesh),
                           "mesh_sha256": content_digest(args.mesh), "archival_observations": str(args.observations),
                           "observations": shot.starts[-1], "replay": str(args.replay),
                           "replay_sha256": content_digest(args.replay), "camera_pair": str(args.pair / "lead-cut.json"),
                           "steps_shown": shot.steps.tolist(), "stage_frames": dict(stage_rows),
                           "visible_camera_to_nearest_lidar_max_ms": sync_limit,
                           "split_to_shared_projection_residual_px": shot.registration(),
                           "fixed_semantic_bounds_px": shot.fixed_semantic_bounds(),
                           "accumulation_and_step60_exact": True, "sha256": content_digest(staging)})
            report_path.write_text(json.dumps(report, indent=2) + "\n")
            frame_map.replace(args.output.with_suffix(".frames.jsonl"))
            report_path.replace(args.output.with_suffix(".verify.json"))
            staging.replace(args.output)
            print(json.dumps(report, indent=2), flush=True)
    finally:
        shot.data.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesh", type=Path, required=True, help="region-008-white-textured.npz")
    parser.add_argument("--raw", type=Path, required=True, help="nuScenes v1.0-trainval root")
    parser.add_argument("--pair", type=Path, required=True, help="folder with lead-cut.json and sensors.json")
    parser.add_argument("--observations", type=Path, required=True, help="observations.h5 from demo.crowd export")
    parser.add_argument("--observation-manifest", type=Path, required=True, help="observations.json from demo.crowd export")
    parser.add_argument("--replay", type=Path, required=True, help="regions/008.npz from the evaluate replay")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--contact", type=Path)
    write(parser.parse_args())


if __name__ == "__main__":
    main()
