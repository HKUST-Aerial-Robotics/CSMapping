"""Shared RGB drawing, camera projection and video encoding for the demos."""

from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
import json
from pathlib import Path
import struct
import subprocess
import tempfile

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

BACKGROUND = (10, 17, 25)
INK = (241, 247, 249)
MUTED = (155, 178, 191)
TRACE = (226, 242, 255)
PALETTE = ((255, 194, 101), (82, 222, 240), (173, 155, 255))
NEAR_CLIP = 0.15


def _unit(vector):
    norm = np.linalg.norm(vector)
    if norm < 1e-8:
        raise ValueError("Camera vectors must have a nonzero length")
    return vector / norm


@dataclass(frozen=True)
class Camera:
    eye: np.ndarray
    axes: np.ndarray
    width: int
    height: int
    focal: float

    @classmethod
    def look_at(cls, eye, target, width, height, fov_degrees=48, up=(0, 0, 1)):
        """Build a perspective camera with vertical field of view in degrees."""
        eye = np.asarray(eye, dtype=float)
        forward = _unit(np.asarray(target, dtype=float) - eye)
        right = _unit(np.cross(forward, up))
        down = _unit(np.cross(forward, right))
        focal = height / (2 * np.tan(np.deg2rad(fov_degrees) / 2))
        return cls(eye, np.stack([right, down, forward]), width, height, focal)

    def project(self, points):
        local = (np.asarray(points) - self.eye) @ self.axes.T
        depth = local[:, 2]
        divisor = np.where(np.abs(depth) > 1e-8, depth, 1e-8)
        xy = local[:, :2] * (self.focal / divisor)[:, None]
        xy += (self.width * 0.5, self.height * 0.5)
        return xy, depth


def follow_pose(position, heading, *, distance=18, offset=5, altitude=11, look_ahead=12):
    position = np.asarray(position, dtype=float)
    forward = np.r_[_unit(np.asarray(heading, dtype=float)[:2]), 0.0]
    side = np.array([-forward[1], forward[0], 0.0])
    eye = position - distance * forward + offset * side + [0.0, 0.0, altitude]
    target = position + look_ahead * forward
    return eye, target


def follow_camera(position, heading, width, height, *, distance=18, offset=5, altitude=11,
                  look_ahead=12, fov_degrees=48):
    eye, target = follow_pose(
        position, heading, distance=distance, offset=offset, altitude=altitude, look_ahead=look_ahead,
    )
    return Camera.look_at(eye, target, width, height, fov_degrees)


def trajectory(canvas, camera, points, color, width=3):
    """Draw contiguous segments in front of the near plane."""
    xy, depth = camera.project(points)
    visible = (depth > NEAR_CLIP) & np.isfinite(xy).all(axis=1)
    edges = np.flatnonzero(np.diff(np.r_[False, visible, False]))
    for start, stop in edges.reshape(-1, 2):
        if stop - start >= 2:
            path = np.rint(np.clip(xy[start:stop], -30_000, 30_000)).astype(np.int32)
            cv2.polylines(canvas, [path], False, tuple(int(c) for c in color), max(1, round(width)), cv2.LINE_AA)


def point_cloud(canvas, camera, points, *, color=(102, 129, 147), strength=1.0, radius=0):
    """Project already selected LiDAR samples, with depth fog in the viewer."""
    xy, depth = camera.project(points)
    visible = (
        (depth > NEAR_CLIP) & (xy[:, 0] >= 0) & (xy[:, 0] < camera.width)
        & (xy[:, 1] >= 0) & (xy[:, 1] < camera.height)
    )
    x, y = xy[visible].astype(np.int32).T
    fog = np.minimum(1.0, strength * (0.26 + 0.74 * np.exp(-depth[visible] / 67)))
    matte = np.asarray(BACKGROUND, dtype=np.float32)
    colors = (matte + fog[:, None] * (np.asarray(color) - matte)).astype(np.uint8)
    offsets = [(0, 0)]
    if radius > 0:
        offsets += [(xx, yy) for yy in range(-radius, radius + 1) for xx in range(-radius, radius + 1)
                    if 0 < xx * xx + yy * yy <= radius * radius]
    for dx, dy in offsets:
        px = np.clip(x + dx, 0, camera.width - 1)
        py = np.clip(y + dy, 0, camera.height - 1)
        np.maximum.at(canvas, (py, px), colors)


@lru_cache(maxsize=32)
def _font(size, bold):
    style = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    try:
        return ImageFont.truetype(style, size)
    except OSError:
        return ImageFont.load_default(size=size)


@lru_cache(maxsize=512)
def _text_mask(label, size, bold):
    font = _font(size, bold)
    left, top, right, bottom = font.getbbox(label, anchor="lt")
    mask = Image.new("L", (max(1, right - min(0, left)), max(1, bottom - top)))
    ImageDraw.Draw(mask).text((-min(0, left), -top), label, fill=255, font=font, anchor="lt")
    return np.asarray(mask)


def text(canvas, label, xy, size, color=INK, *, bold=False):
    """Draw antialiased text at a top-left position in canvas pixels."""
    if not label:
        return
    mask = _text_mask(label, max(1, round(size)), bold)
    x, y = map(round, xy)
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(canvas.shape[1], x + mask.shape[1]), min(canvas.shape[0], y + mask.shape[0])
    if x0 >= x1 or y0 >= y1:
        return
    alpha = mask[y0 - y:y1 - y, x0 - x:x1 - x, None].astype(np.uint16)
    region = canvas[y0:y1, x0:x1]
    region[:] = ((region * (255 - alpha) + np.asarray(color, dtype=np.uint16) * alpha + 127) // 255)


def image_inset(canvas, rgb, box, label=None):
    """Fit an RGB view into the inset without changing its aspect ratio."""
    x, y, width, height = map(round, box)
    if x < 0 or y < 0 or x + width > canvas.shape[1] or y + height > canvas.shape[0]:
        raise ValueError("The camera inset is outside the canvas")
    image_h, image_w = rgb.shape[:2]
    scale = min(width / image_w, height / image_h)
    resized = cv2.resize(rgb, (max(1, round(image_w * scale)), max(1, round(image_h * scale))),
                         interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    offset_x = x + (width - resized.shape[1]) // 2
    offset_y = y + (height - resized.shape[0]) // 2
    canvas[y:y + height, x:x + width] = BACKGROUND
    canvas[offset_y:offset_y + resized.shape[0], offset_x:offset_x + resized.shape[1]] = resized
    cv2.rectangle(canvas, (x, y), (x + width - 1, y + height - 1), MUTED, 1, cv2.LINE_AA)
    if label:
        size = max(9, round(height * 0.09))
        cv2.rectangle(canvas, (x + 1, y + height - round(size * 1.65)),
                      (x + width - 2, y + height - 2), BACKGROUND, -1)
        text(canvas, label, (x + round(size * 0.65), y + height - round(size * 1.33)), size, bold=True)


def frustum(canvas, camera, rgb, sensor_to_world, intrinsics, depth=3.5):
    """Project a calibrated image plane from the very RGB used for its inset."""
    height, width = rgb.shape[:2]
    pixels = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], np.float32)
    rays = np.c_[pixels, np.ones(4)] @ np.linalg.inv(intrinsics).T
    origin = np.asarray(sensor_to_world)[:3, 3]
    corners = (depth * rays) @ np.asarray(sensor_to_world)[:3, :3].T + origin
    xy, distance = camera.project(np.vstack([corners, origin]))
    if np.any(distance <= NEAR_CLIP):
        return
    plane = xy[:4].astype(np.float32)
    left, top = np.maximum(np.floor(plane.min(axis=0)), [0, 0]).astype(int)
    right, bottom = np.minimum(np.ceil(plane.max(axis=0)) + 1, [camera.width, camera.height]).astype(int)
    if left >= right or top >= bottom:
        return
    pixels_local = plane - np.asarray([left, top], dtype=np.float32)
    transform = cv2.getPerspectiveTransform(pixels, pixels_local)
    size = (right - left, bottom - top)
    patch = canvas[top:bottom, left:right]
    # With an explicit copy, BORDER_TRANSPARENT retains the canvas outside the quadrilateral.
    patch[:] = cv2.warpPerspective(rgb, transform, size, dst=patch.copy(), borderMode=cv2.BORDER_TRANSPARENT)
    polygon = np.rint(plane).astype(np.int32)
    cv2.polylines(canvas, [polygon], True, TRACE, 1, cv2.LINE_AA)
    center = tuple(np.rint(xy[4]).astype(int))
    for vertex in polygon:
        cv2.line(canvas, center, tuple(vertex), TRACE, 1, cv2.LINE_AA)


class VideoWriter:
    """Stream RGB frames to an atomic H.264 Baseline MP4."""

    def __init__(self, output, width, height, fps=30):
        if min(width, height, fps) < 1 or width % 2 or height % 2:
            raise ValueError("Video dimensions must be positive and even, with positive frame rate")
        self.output = Path(output)
        self.width = width
        self.height = height
        self.fps = fps
        self.frames = 0

    def __enter__(self):
        self.output.parent.mkdir(parents=True, exist_ok=True)
        self._directory = tempfile.TemporaryDirectory(prefix=".encoding-", dir=self.output.parent)
        self._partial = Path(self._directory.name) / "render.mp4"
        self._stderr = tempfile.TemporaryFile(mode="w+b")
        command = [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-f", "rawvideo",
            "-pix_fmt", "rgb24", "-s", f"{self.width}x{self.height}", "-r", str(self.fps),
            "-i", "pipe:0", "-an", "-c:v", "libx264", "-threads", "4", "-preset", "fast", "-crf", "17",
            "-profile:v", "baseline", "-pix_fmt", "yuv420p", "-bf", "0", "-movflags", "+faststart",
            str(self._partial),
        ]
        try:
            self._encoder = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=self._stderr)
        except BaseException:
            self._stderr.close()
            self._directory.cleanup()
            raise
        return self

    def write(self, rgb):
        if rgb.shape != (self.height, self.width, 3) or rgb.dtype != np.uint8:
            raise ValueError(f"Expected RGB uint8 frames with shape {(self.height, self.width, 3)}")
        self._encoder.stdin.write(memoryview(np.ascontiguousarray(rgb)))
        self.frames += 1

    def __exit__(self, exc_type, exc, _traceback):
        try:
            try:
                self._encoder.stdin.close()
            except BrokenPipeError:
                pass
            if exc_type is not None and exc_type is not BrokenPipeError and self._encoder.poll() is None:
                self._encoder.terminate()
            returncode = self._encoder.wait()
            if exc_type is None or exc_type is BrokenPipeError:
                if returncode or self.frames == 0:
                    self._stderr.seek(0)
                    message = self._stderr.read().decode(errors="replace").strip()
                    raise RuntimeError(f"FFmpeg output failed ({returncode}): {message}") from exc
                self._partial.replace(self.output)
        finally:
            self._stderr.close()
            self._directory.cleanup()


def _faststart(path):
    size = path.stat().st_size
    with path.open("rb") as handle:
        while handle.tell() + 8 <= size:
            offset = handle.tell()
            length, name = struct.unpack(">I4s", handle.read(8))
            header = 8
            if length == 1:
                if handle.tell() + 8 > size:
                    return False
                length, = struct.unpack(">Q", handle.read(8))
                header = 16
            elif length == 0:
                length = size - offset
            if length < header or offset + length > size:
                return False
            if name == b"moov":
                return True
            if name == b"mdat":
                return False
            handle.seek(offset + length)
    return False


def verify_video(path, width, height, fps=30, *, frames=None):
    """Check stream properties, frame count, atom order and full decoding."""
    path = Path(path)
    data = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0", "-show_streams",
        "-of", "json", str(path),
    ]))
    stream = data["streams"][0]
    frame_count = int(stream["nb_read_frames"])
    report = {
        "codec": stream["codec_name"], "profile": stream["profile"], "width": stream["width"],
        "height": stream["height"], "pix_fmt": stream["pix_fmt"], "has_b_frames": stream["has_b_frames"],
        "fps": stream["r_frame_rate"], "avg_fps": stream["avg_frame_rate"],
        "frames": frame_count, "duration_s": float(stream["duration"]), "faststart": _faststart(path),
    }
    if not (
        report["codec"] == "h264" and report["profile"] in {"Baseline", "Constrained Baseline"}
        and (report["width"], report["height"]) == (width, height) and report["pix_fmt"] == "yuv420p"
        and report["has_b_frames"] == 0 and Fraction(report["fps"]) == fps
        and Fraction(report["avg_fps"]) == fps and report["faststart"] and frame_count > 0
        and (frames is None or frame_count == frames)
    ):
        raise ValueError(f"Unexpected video specification: {report}")
    subprocess.run([
        "ffmpeg", "-v", "error", "-xerror", "-threads", "4", "-i", str(path),
        "-map", "0:v:0", "-f", "null", "-",
    ], check=True)
    report["full_decode"] = True
    return report
