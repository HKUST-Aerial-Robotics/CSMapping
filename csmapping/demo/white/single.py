"""Render a single-drive film from a scene export and a LiDAR mesh.

Default: photo-shaded mesh, the stitched raw detector outputs while driving (thin: past frames,
bold: current frame), the three front cameras as one panorama inset, then an overhead ending that
wipes from the raw-output mosaic to the vector map to the Full GT.
--style original|photo|dark|clean only changes the mesh shading. --progress accumulate shows
accumulated semantic cells instead; --progress prefix replays prefix fits stored in the export.
"""

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import csv
from functools import lru_cache
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree

from csmapping.demo.common import Camera, VideoWriter, follow_pose, verify_video
from . import overlay
from .mesh import StaticMesh
from .overlay import PALETTE, floating_rgb
from .panorama import Panorama

STYLES = {
    # bg, underlay, ink, ground (lo, hi, gamma), facade contrast, terrain strength in stills, trace
    'original': dict(bg=(255, 255, 255), under=(255, 255, 255), ink=(24, 32, 34), ground=None, facade=1.0, still=.31,
                     trace=(37, 47, 53), sub=(64, 80, 85), point_strength=.32),
    'photo': dict(bg=(255, 255, 255), under=(255, 255, 255), ink=(24, 32, 34), ground=(62, 236, 1.35), facade=1.35,
                  still=.92, trace=(37, 47, 53), sub=(64, 80, 85), point_strength=.85),
    'dark': dict(bg=(16, 20, 26), under=(16, 20, 26), ink=(236, 240, 242), ground=(24, 150, 1.25), facade=.75,
                 still=1.0, trace=(236, 240, 242), sub=(170, 182, 188), point_strength=.9),
    'clean': dict(bg=(255, 255, 255), under=(255, 255, 255), ink=(24, 32, 34), ground='flat', facade=None,
                  still=1.0, trace=(37, 47, 53), sub=(64, 80, 85), point_strength=.85),
}
STYLE = dict(STYLES['original'])
PROGRESS = 'prefix'
WHITE = STYLE['bg']


def caption(canvas, label, xy, size, color=None, **kw):
    if color is None or color == (64, 80, 85):
        color = STYLE['ink'] if color is None else STYLE['sub']
    kw.setdefault('halo', 0 if STYLE['bg'] != (255, 255, 255) else 1)
    overlay.caption(canvas, label, xy, size, color, **kw)


def semantic_key(canvas, xy, *, scale=1.0, alpha=1.0):
    x, y = xy
    size = max(11, round(31 * scale))
    swatch, gap = round(33 * scale), round(13 * scale)
    for label, color in zip(overlay.LABELS, PALETTE, strict=True):
        center = round(y + size * 0.47)
        cv2.line(canvas, (round(x), center), (round(x + swatch), center), _line_color(color), max(2, round(5 * scale)), cv2.LINE_AA)
        caption(canvas, label, (x + swatch + gap, y), size)
        x += swatch + gap + overlay._font(size, False).getlength(label) + round(33 * scale)


def _line_color(color):
    if STYLE['bg'] == (255, 255, 255):
        return color
    # brighten the semantic palette on dark backgrounds, keeping hue
    c = np.asarray(color, float)
    return tuple(np.rint(np.clip(c + (255 - c) * .38, 0, 255)).astype(int).tolist())


def _restyle_mesh(mesh):
    ground = STYLE['ground']
    if ground is None:
        return
    if ground == 'flat':
        mesh.atlas = np.zeros((1, 1, 3), np.uint8)
        terrain = np.zeros(len(mesh.colors), bool)
        terrain[mesh.triangles[mesh.face_kind == 0].ravel()] = True
        mesh.colors = mesh.colors.copy()
        mesh.colors[terrain] = (226, 228, 230)
        keep = mesh.face_kind == 0
        mesh.triangles, mesh.face_kind = mesh.triangles[keep], mesh.face_kind[keep]
        mesh.opacity = np.ones_like(mesh.opacity)
        return
    lo, hi, gamma = ground
    atlas = mesh.atlas.astype(np.float32)
    gray = atlas.mean(axis=2)
    p5, p97 = np.percentile(gray, [5, 97])
    t = np.clip((gray - p5) / max(p97 - p5, 1), 0, 1) ** gamma
    target = lo + (hi - lo) * t
    scale = target / np.maximum(gray, 1)
    mesh.atlas = np.clip(atlas * scale[..., None], 0, 255).astype(np.uint8)
    colors = mesh.colors.astype(np.float32)
    mean = colors.mean(axis=1, keepdims=True)
    facade = STYLE['facade']
    if STYLE['bg'] == (255, 255, 255):
        colors = mean + (colors - mean) * facade - (255 - mean) * .18
    else:
        colors = (mean * .42 + (colors - mean) * facade)
    mesh.colors = np.clip(colors, 0, 255).astype(np.uint8)
    mesh.opacity = np.maximum(mesh.opacity, .92).astype(np.float32)



CLASSES = ("ped_crossing", "divider", "boundary")
COLORS = dict(zip(CLASSES, PALETTE, strict=True))
FOV = 47
DRIVE_END, LIFT_END, WIPE_START, WIPE_END, END = 20.0, 24.5, 27.5, 28.8, 32.0
# stitch mode ending: raw-output mosaic -> wipe -> vector map -> wipe -> Full GT
RAW_HOLD, RAW_WIPE, MAP_HOLD, GT_WIPE, STITCH_END = 26.0, 27.2, 29.6, 30.8, 34.0
PANORAMA = False
OVERHEAD_FIT = False


def _ease(x):
    x = np.clip(x, 0, 1)
    return x * x * x * (10 + x * (-15 + 6 * x))


def _blend(a, b, x):
    return (1 - x) * np.asarray(a) + x * np.asarray(b)


def _tint(color, strength):
    return tuple(np.rint(_blend(STYLE['bg'], _line_color(color), strength)).astype(int).tolist())


def _unit(x):
    return x / np.linalg.norm(x)


def _dense(xy, spacing=.20):
    xy = np.asarray(xy, dtype=float).reshape(-1, 2)
    if len(xy) < 2:
        return xy
    distance = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
    count = max(2, int(np.ceil(distance[-1] / spacing)) + 1)
    steps = np.linspace(0, distance[-1], count)
    return np.column_stack([np.interp(steps, distance, axis) for axis in xy.T])


@lru_cache(maxsize=68)
def _photo(path):
    rgb = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if rgb is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(cv2.resize(rgb, (960, 540), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)


def _visible(camera, points, surface):
    uv, z = camera.project(points)
    mask = (z > .45) & np.isfinite(uv).all(axis=1) & (np.abs(uv) < 24_000).all(axis=1)
    inside = mask & (uv >= 0).all(axis=1) & (uv < [camera.width, camera.height]).all(axis=1)
    if surface is not None:
        px = uv[inside].astype(np.int32)
        mask[inside] &= z[inside] <= surface[px[:, 1], px[:, 0]] + .30
    return uv, mask


def _draw_line(canvas, camera, points, color, width, surface=None, bridge_visibility=0.0):
    if len(points) < 2:
        return
    uv, mask = _visible(camera, points, surface)
    if bridge_visibility and surface is not None:
        hidden_runs = np.flatnonzero(np.diff(np.r_[False, ~mask, False]))
        for start, stop in hidden_runs.reshape(-1, 2):
            if start > 0 and stop < len(points):
                arclength = np.linalg.norm(np.diff(points[start-1:stop+1], axis=0), axis=1).sum()
                if arclength <= bridge_visibility:
                    mask[start:stop] = True
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    for start, stop in edges.reshape(-1, 2):
        if stop - start >= 2:
            cv2.polylines(canvas, [np.rint(uv[start:stop] * 16).astype(np.int32)],
                          False, color, max(1, round(width)), cv2.LINE_AA, shift=4)


def _draw_points(canvas, camera, points, color, surface=None, radius=0):
    if not len(points):
        return
    uv, mask = _visible(camera, points, surface)
    y_max, x_max = canvas.shape[:2]
    mask &= (uv >= 0).all(axis=1) & (uv < [x_max, y_max]).all(axis=1)
    yy, xx = np.rint(uv[mask]).astype(np.int32).T[::-1]
    offsets = ((0, 0), (0, 1), (1, 0)) if radius else ((0, 0),)
    for dy, dx in offsets:
        canvas[np.clip(yy + dy, 0, y_max - 1), np.clip(xx + dx, 0, x_max - 1)] = color


def _textured_frustum(canvas, camera, rgb, pose, intrinsics, scale, strength):
    """Texture a physical CAM_FRONT projection plane with the inset's same array."""
    h, w = rgb.shape[:2]
    uv = np.float32([[0, 0], [w-1, 0], [w-1, h-1], [0, h-1]])
    xyz = 2.9 * (np.c_[uv, np.ones(4)] @ np.linalg.inv(intrinsics).T)
    corners = xyz @ pose[:3, :3].T + pose[:3, 3]
    polygon, depths = camera.project(np.vstack((corners, pose[:3, 3])))
    if np.any(depths <= .45):
        return False
    corners = polygon[:4].astype(np.float32)
    left, top = np.maximum(np.floor(corners.min(axis=0)), 0).astype(int)
    right, bottom = np.minimum(np.ceil(corners.max(axis=0)) + 1, [camera.width, camera.height]).astype(int)
    if left >= right or top >= bottom:
        return False
    patch = canvas[top:bottom, left:right]
    homography = cv2.getPerspectiveTransform(uv, corners - np.float32([left, top]))
    plane = cv2.warpPerspective(rgb, homography, (right-left, bottom-top), dst=patch.copy(),
                                borderMode=cv2.BORDER_TRANSPARENT)
    patch[:] = cv2.addWeighted(plane, strength, patch, 1-strength, 0)
    outline = _tint(STYLE['trace'], strength)
    corners = np.rint(corners).astype(np.int32)
    cv2.polylines(canvas, [corners], True, outline, max(1, round(2 * scale)), cv2.LINE_AA)
    foot = tuple(np.rint(polygon[4]).astype(np.int32))
    for vertex in corners:
        cv2.line(canvas, foot, tuple(vertex), outline, max(1, round(scale)), cv2.LINE_AA)
    return True


class Scene:
    def __init__(self, assets, raw, asset, width, height, *, fitted_only=False):
        self.scene_file = assets / "scene-map.json"
        self.sensor_file = assets / "sensors.json"
        data = json.loads(self.scene_file.read_text())
        self.scene = data["scene_id"]
        self.place = data["map_location"].replace("-", " ").title()
        self.raw = raw
        self.asset = asset
        self.width, self.height = width, height
        self.scale = width / 1920
        self.fitted_only = fitted_only
        self.map_times = np.asarray(data["timestamps"], dtype=np.int64)
        self.origin = np.r_[np.asarray(data["limits"]).mean(axis=0), 0.]
        streams = json.loads(self.sensor_file.read_text())[self.scene]
        self.cameras = streams["CAM_FRONT"]
        self.side = {c: streams[c] for c in ("CAM_FRONT_LEFT", "CAM_FRONT_RIGHT") if c in streams}
        self.panorama = None
        if PANORAMA and len(self.side) == 2:
            first = {"CAM_FRONT": self.cameras[0], **{c: v[0] for c, v in self.side.items()}}
            self.panorama = Panorama(first, source_size=(960, 540), height=300)
            self.side_times = {c: np.asarray([r["timestamp"] for r in v], np.int64) for c, v in self.side.items()}
        self.cam_times = np.asarray([item["timestamp"] for item in self.cameras], dtype=np.int64)
        self.ego_poses = np.asarray([item["ego_to_world"] for item in self.cameras])
        self.cam_poses = np.asarray([item["sensor_to_world"] for item in self.cameras])
        self.cam_poses[:, :3, 3] -= self.origin
        raw_xy = self.ego_poses[:, :2, 3]
        yaw = np.unwrap(np.arctan2(self.ego_poses[:, 1, 0], self.ego_poses[:, 0, 0]))
        self.yaw = gaussian_filter1d(yaw, 2.3, mode="nearest")
        self.surface = StaticMesh(asset)
        _restyle_mesh(self.surface)
        self.track = self._ground(raw_xy, .11)
        self.smooth_position = gaussian_filter1d(self.track, 2.6, axis=0, mode="nearest")
        offsets = self.map_times[-1] - self.map_times[0]
        self.playback = PchipInterpolator(
            [0, 1.4, 11.5, DRIVE_END], [2_150_000, 4_500_000, 12_700_000, offsets]
        )
        self.fits = {int(prefix): self._vectors(rows) for prefix, rows in data["fits"].items()}
        self.features = self.fits[len(self.map_times)]
        self.truth = self._vectors(data["full_gt"])
        self.observed = [self._vectors(rows) for rows in data["observations"]]
        self.points = [
            {name: self._ground(grid, .09) for name, grid in frame.items()}
            for frame in data["accumulated"]
        ]
        self.raw_points = [dict(frame) for frame in self.points]
        trees = {prefix: {
            name: cKDTree(np.concatenate([points[:, :2] for label, points, _ in rows if label == name]))
            for name in {row[0] for row in rows}
        } for prefix, rows in self.fits.items()}
        for index, frame in enumerate(self.points, start=1):
            prefix = max((value for value in self.fits if value <= index), default=0)
            for label, tree in trees.get(prefix, {}).items():
                geometry = frame[label]
                if len(geometry):
                    frame[label] = geometry[tree.query(geometry[:, :2])[0] > .55]
        self.overhead_eye, self.overhead_target, self.overhead_up = self._overhead()
        self._hold = {}

    def _ground(self, xy, clearance):
        xy = np.asarray(xy, dtype=float).reshape(-1, 2)
        return np.column_stack([xy, self.surface.height_at(xy) + clearance]) - self.origin

    def _vectors(self, rows):
        return [(row["cls_name"], self._ground(_dense(row["geom"]) if row["type"] != "points" else row["geom"], .08),
                 row["type"] == "points") for row in rows]

    def _overhead(self):
        outline = np.concatenate([points[:, :2] for _, points, _ in (*self.features, *self.truth)])
        angle = np.deg2rad(34)
        if OVERHEAD_FIT:
            # Put the map's long axis along the screen width so the whole drive fills the frame.
            centred = outline - outline.mean(axis=0)
            _, _, vt = np.linalg.svd(centred, full_matrices=False)
            angle = float(np.arctan2(vt[0, 1], vt[0, 0]))
        right = np.array([np.cos(angle), np.sin(angle)])
        up = np.array([-right[1], right[0], 0.])
        basis = np.column_stack([right, up[:2]])
        relative = outline @ basis
        low, high = relative.min(0), relative.max(0)
        span = high - low
        center = ((low + high) / 2) @ basis.T - .013 * span[1] * up[:2]
        focal = self.height / (2 * np.tan(np.deg2rad(FOV / 2)))
        z = max(span[0] / (.92 * self.width), span[1] / (.866 * self.height)) * focal
        target = np.r_[center, .10]
        return target + [0, 0, z], target, up

    def _virtual_camera(self, time, source, lift):
        position = np.array([np.interp(source, self.cam_times, col) for col in self.smooth_position.T])
        yaw = np.interp(source, self.cam_times, self.yaw)
        heading = np.array([np.cos(yaw), np.sin(yaw)])
        rise = _ease((time - 1.0) / 10.0)
        side = 6.0 * _ease((time - 2.5) / 8.5)
        eye, target = follow_pose(position, heading, distance=14+8*rise, offset=side,
                                  altitude=23-3*rise, look_ahead=9+rise)
        eye = _blend(eye, self.overhead_eye, lift)
        target = _blend(target, self.overhead_target, lift)
        forward = _unit(target - eye)
        # Blend the camera's roll in its own viewing plane as it tilts overhead.
        chase = np.array([0., 0., 1.]) - forward * forward[2]
        fixed = self.overhead_up - forward * (self.overhead_up @ forward)
        fixed = _unit(fixed)
        if np.linalg.norm(chase) < 1e-6:
            return Camera.look_at(eye, target, self.width, self.height, FOV, fixed)
        chase = _unit(chase)
        theta = np.arctan2(forward @ np.cross(chase, fixed), fixed @ chase)
        turn = theta * _ease(lift)
        view_up = np.cos(turn) * chase + np.sin(turn) * np.cross(forward, chase)
        return Camera.look_at(eye, target, self.width, self.height, FOV, view_up)

    def _trace(self, canvas, camera, path, strength=1.0, surface=None, marker=True):
        s = self.scale
        _draw_line(canvas, camera, path, STYLE['under'], max(3, round(7 * s)), surface)
        _draw_line(canvas, camera, path, _tint(STYLE['trace'], strength), max(2, round(4.3 * s)), surface)
        if marker:
            uv, visible = _visible(camera, path[-1:], surface)
            if visible[0]:
                px = tuple(np.rint(uv[0]).astype(int))
                cv2.circle(canvas, px, max(3, round(9 * s)), STYLE['under'], -1, cv2.LINE_AA)
                cv2.circle(canvas, px, max(2, round(5 * s)), STYLE['trace'], -1, cv2.LINE_AA)

    def _linework(self, canvas, camera, vectors, surface, final, strength=1.):
        core = max(2, round((6.0 if final else 5.7) * self.scale))
        underlay = core + max(1, round(1.7 * self.scale))
        bridge_visibility = 0.85 if self.fitted_only else 0.0
        for _, geo, dots in vectors:
            if not dots:
                _draw_line(canvas, camera, geo, STYLE['under'], underlay, surface, bridge_visibility)
        for label, geo, dots in vectors:
            color = _tint(COLORS[label], strength)
            if dots:
                _draw_points(canvas, camera, geo, color, surface, radius=int(self.scale >= .73))
            else:
                _draw_line(canvas, camera, geo, color, core, surface, bridge_visibility)

    def _raw_mosaic(self, canvas, camera, count, depth, strength=1.0, current=True, overhead=False):
        """Every past per-frame detection, thin and light; the current frame on top, full strength."""
        thin = max(1, round((2.6 if overhead else 2.0) * self.scale))
        light = .62 if overhead else .42
        for rows in self.observed[:max(0, count - 1)]:
            for label, geo, dots in rows:
                if not dots:
                    _draw_line(canvas, camera, geo, _tint(COLORS[label], light * strength), thin, depth)
        if current and count:
            self._linework(canvas, camera, self.observed[count - 1], depth, final=False, strength=.95 * strength)

    def _still_map(self, camera, truth):
        key = truth if isinstance(truth, str) else bool(truth)
        if key not in self._hold:
            stage = np.full((self.height, self.width, 3), STYLE['bg'], np.uint8)
            self.surface.draw(stage, camera, origin=self.origin, strength=STYLE['still'], terrain_only=True)
            if key == 'raw':
                self._raw_mosaic(stage, camera, len(self.observed) + 1, None, current=False, overhead=True)
            else:
                self._linework(stage, camera, self.truth if truth else self.features, None, final=True)
            self._trace(stage, camera, self.track, .65, marker=False)
            self._hold[key] = stage
        return self._hold[key]

    def frame(self, at):
        width, height, scale = self.width, self.height, self.scale
        stamp = int(self.map_times[0] + self.playback(min(at, DRIVE_END)))
        near = np.searchsorted(self.cam_times, stamp).clip(1, len(self.cam_times) - 1)
        if stamp - self.cam_times[near - 1] <= self.cam_times[near] - stamp:
            near -= 1
        count = int(np.searchsorted(self.map_times, stamp, side="right"))
        fitted = max((step for step in self.fits if step <= count), default=0)
        record = self.cameras[near]
        lift = _ease((at - DRIVE_END) / (LIFT_END - DRIVE_END))
        camera = self._virtual_camera(at, stamp, lift)
        camera_opacity = 1.0 - _ease((at - DRIVE_END) / 1.4)
        frustum_visible = False
        if at >= LIFT_END and PROGRESS == 'stitch':
            def wipe(a, b, t0, t1):
                out = self._still_map(camera, a).copy()
                x = round(width * _ease((at - t0) / (t1 - t0)))
                out[:, :x] = self._still_map(camera, b)[:, :x]
                return out
            if at < RAW_HOLD:
                canvas, stage = self._still_map(camera, 'raw').copy(), 'raw-mosaic'
            elif at < RAW_WIPE:
                canvas, stage = wipe('raw', False, RAW_HOLD, RAW_WIPE), 'raw-to-map-wipe'
            elif at < MAP_HOLD:
                canvas, stage = self._still_map(camera, False).copy(), 'final-vector-map'
            elif at < GT_WIPE:
                canvas, stage = wipe(False, True, MAP_HOLD, GT_WIPE), 'map-to-gt-wipe'
            else:
                canvas, stage = self._still_map(camera, True).copy(), 'full-gt'
        elif at >= LIFT_END:
            canvas = self._still_map(camera, truth=at >= WIPE_END).copy()
            if WIPE_START <= at < WIPE_END:
                x = round(width * _ease((at - WIPE_START) / (WIPE_END - WIPE_START)))
                canvas[:, :x] = self._still_map(camera, truth=True)[:, :x]
            stage = "full-gt" if at >= WIPE_END else "compare-wipe" if at >= WIPE_START else "final-vector-map"
        else:
            canvas = np.full((height, width, 3), STYLE['bg'], np.uint8)
            strength = 1 - .69 * lift if STYLE['ground'] is None else 1 - (1 - STYLE['still']) * lift
            raw_depth = self.surface.draw(canvas, camera, origin=self.origin, strength=strength)
            intro_facades = .45 + .55 * _ease((at - .4) / 4.1)
            facade_out = max(1 - intro_facades, _ease((at - (LIFT_END - 1.4)) / 1.4))
            terrain_depth = None
            if facade_out > 0 or self.fitted_only:
                terrain = np.full_like(canvas, 0); terrain[:] = STYLE['bg']
                terrain_depth = self.surface.draw(terrain, camera, origin=self.origin, strength=strength,
                                                  terrain_only=True)
                if facade_out > 0:
                    canvas = cv2.addWeighted(canvas, 1 - facade_out, terrain, facade_out, 0)
            depth = raw_depth if facade_out < .66 else None
            if PROGRESS == 'stitch':
                self._raw_mosaic(canvas, camera, count, terrain_depth if self.fitted_only else depth)
            if PROGRESS == 'accumulate':
                appear = _ease((at - (DRIVE_END - .6)) / 1.6)
                if appear < .98:
                    for label, geometry in self.raw_points[count-1].items():
                        _draw_points(canvas, camera, geometry, _tint(COLORS[label], STYLE['point_strength'] * (1 - appear)),
                                     terrain_depth if self.fitted_only else depth, radius=1)
                    self._linework(canvas, camera, self.observed[count-1], terrain_depth if self.fitted_only else depth,
                                   final=False, strength=.9 * (1 - appear))
                if appear > .02:
                    self._linework(canvas, camera, self.features, terrain_depth if self.fitted_only else depth,
                                   final=True, strength=appear)
            elif not self.fitted_only and lift < .96:
                for label, geometry in self.points[count-1].items():
                    _draw_points(canvas, camera, geometry, _tint(COLORS[label], STYLE['point_strength'] * (1 - lift)),
                                 depth, radius=int(scale > .75))
            if PROGRESS in ('accumulate', 'stitch'):
                pass
            elif fitted:
                map_depth = terrain_depth if self.fitted_only else depth
                self._linework(canvas, camera, self.fits[fitted], map_depth, final=lift > .89)
            elif not self.fitted_only:
                self._linework(canvas, camera, self.observed[count-1], depth, final=False, strength=.73)
            self._trace(canvas, camera, self.track[:near+1], 1-.35*lift, depth)
            if camera_opacity > .01:
                rgb = _photo(self.raw / record["filename"])
                k = np.asarray(record["intrinsics"]).copy()
                k[0] *= rgb.shape[1] / record["width"]
                k[1] *= rgb.shape[0] / record["height"]
                mount = np.vstack([self.track[near], self.cam_poses[near, :3, 3]])
                _draw_line(canvas, camera, mount, _tint(STYLE['trace'], .62 * camera_opacity), 2.1 * scale)
                frustum_visible = _textured_frustum(canvas, camera, rgb, self.cam_poses[near], k, scale, camera_opacity)
                settle = _ease((at - .35) / 1.25)
                inset_width = width * (.39 - .177 * settle)
                inset = rgb
                if self.panorama is not None:
                    images = []
                    for channel in ('CAM_FRONT_LEFT', 'CAM_FRONT', 'CAM_FRONT_RIGHT'):
                        if channel == 'CAM_FRONT':
                            images.append(rgb)
                            continue
                        j = int(np.argmin(np.abs(self.side_times[channel] - record['timestamp'])))
                        images.append(_photo(self.raw / self.side[channel][j]['filename']))
                    inset = self.panorama.compose(images)
                    inset_width = width * (.62 - .14 * settle)
                floating_rgb(canvas, inset, width=round(inset_width), margin=round(46 * scale), alpha=camera_opacity)
            stage = "lift" if at >= DRIVE_END else "follow"

        primary_y = round(50 * scale)
        tx = round(55 * scale)
        if at < 3.4:
            caption(canvas, "CSMapping", (tx, primary_y), round(44 * scale), bold=True)
            caption(canvas, f"One drive  ·  {self.place}", (tx, round(105*scale)), round(29 * scale),
                    color=(64, 80, 85))
        elif at < LIFT_END:
            caption(canvas, f"Single drive  ·  {self.place}", (tx, primary_y), round(33 * scale), bold=True)
        elif PROGRESS == 'stitch':
            title = ("Raw detector outputs, stitched" if at < RAW_WIPE else "CSMapping vector map" if at < GT_WIPE
                     else "Full GT")
            caption(canvas, title, (tx, primary_y), round(38 * scale), bold=True)
            semantic_key(canvas, (tx, height - round(60 * scale)), scale=scale)
        else:
            title = ("Final vector map" if at < WIPE_START
                     else "Full GT comparison" if at < WIPE_END else "Full GT")
            caption(canvas, title, (tx, primary_y), round(38 * scale), bold=True)
            semantic_key(canvas, (tx, height - round(60 * scale)), scale=scale)

        info = {
            "story_time_s": round(at, 6), "stage": stage, "source_timestamp_us": stamp,
            "camera_timestamp_us": record["timestamp"], "camera_token": record["token"],
            "camera_sample_token": record["sample_token"], "rgb_path": record["filename"],
            "camera_visible": int(camera_opacity > .01), "frustum_visible": int(frustum_visible),
            "frustum_and_inset_share_rgb": bool(frustum_visible),
            "canonical_observations": count, "fitted_prefix": fitted,
        }
        return canvas, info


def _frames(scene, times, workers):
    with ThreadPoolExecutor(max_workers=workers) as pool:
        queue = deque()
        for t in times:
            queue.append(pool.submit(scene.frame, t))
            if len(queue) >= 2 * workers:
                yield queue.popleft().result()
        for future in queue:
            yield future.result()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene-export", type=Path, required=True)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--mesh", type=Path, required=True)
    parser.add_argument("--diagnostics", action="store_true",
                        help="prefix mode: overlay accumulated cells and depth-test against facades")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--shot", nargs=2, type=float, action="append",
                        help="Concatenate selected full-story time intervals in a low-res review cut")
    parser.add_argument("--still", nargs="+", type=float, help="Write an image at each full-story timestamp")
    parser.add_argument("--style", choices=sorted(STYLES), default="photo")
    parser.add_argument("--progress", choices=("stitch", "accumulate", "prefix"), default="stitch")
    parser.add_argument("--front-only", action="store_true", help="Inset CAM_FRONT only, not the three-camera panorama")
    parser.add_argument("--fixed-overhead", action="store_true", help="Keep the 34-degree overhead view of the C-version films")
    parser.add_argument("--reference-camera", type=Path, help="Reuse the overhead camera of another export of the same scene")
    args = parser.parse_args()
    if args.width * 9 != args.height * 16 or min(args.width, args.height) <= 0:
        parser.error("Use a positive 16:9 aspect ratio")
    if args.workers < 1 or args.fps < 1:
        parser.error("Frame rate and workers must be positive")
    global PROGRESS, PANORAMA, END, OVERHEAD_FIT
    OVERHEAD_FIT = not args.fixed_overhead
    STYLE.update(STYLES[args.style])
    PROGRESS = args.progress
    PANORAMA = not args.front_only
    if PROGRESS == 'stitch':
        END = STITCH_END
    cv2.setNumThreads(1)
    scene = Scene(args.scene_export, args.raw_root, args.mesh, args.width, args.height, fitted_only=not args.diagnostics)
    if args.reference_camera:
        reference = Scene(args.reference_camera, args.raw_root, args.mesh, args.width, args.height)
        scene.overhead_eye, scene.overhead_target, scene.overhead_up = (
            reference.overhead_eye, reference.overhead_target, reference.overhead_up)
    if args.still:
        args.output.mkdir(parents=True, exist_ok=True)
        for time in args.still:
            rgb, _ = scene.frame(time)
            cv2.imwrite(str(args.output / f"{time:05.1f}.jpg"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        return
    times = []
    for begin, finish in args.shot or [(0, END)]:
        if not 0 <= begin < finish <= END:
            parser.error(f"Use story times between 0 and {END} seconds")
        times.extend(np.arange(round(args.fps * begin), round(args.fps * finish)) / args.fps)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if max(times) >= LIFT_END:
        scene.frame(LIFT_END)
        scene.frame(WIPE_END)
    csv_path = args.output.with_suffix(".frames.csv")
    with VideoWriter(args.output, args.width, args.height, args.fps) as writer, csv_path.open("w", newline="") as log:
        row_writer = None
        for i, (frame, info) in enumerate(_frames(scene, times, args.workers)):
            writer.write(frame)
            row = {"video_frame": i, "video_time_s": round(i / args.fps, 6), **info}
            if row_writer is None:
                row_writer = csv.DictWriter(log, row.keys())
                row_writer.writeheader()
            row_writer.writerow(row)
            if i % (5 * args.fps) == 0:
                print(f"{i}/{len(times)} {info['stage']}", flush=True)
    report = verify_video(args.output, args.width, args.height, args.fps, frames=len(times))
    report.update({"scene": scene.scene, "scene_map": str(scene.scene_file), "sensor_records": str(scene.sensor_file),
                   "mesh_asset": str(scene.asset), "background_rgb": list(STYLE["bg"]), "style": args.style, "progress": PROGRESS,
                   "frame_mapping": str(csv_path), "real_fit_prefixes": list(scene.fits),
                   "final_map_elements": len(scene.features), "full_gt_elements": len(scene.truth)})
    args.output.with_suffix(".verify.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
