"""Cylindrical panorama from the three front cameras (FRONT_LEFT, FRONT, FRONT_RIGHT) of one nuScenes car.

The warp is computed once from calibration (sensor_to_ego, intrinsics), so every output column is a
fixed azimuth in the ego frame. Overlaps blend with weights that fall to zero at each image border.
"""
import cv2
import numpy as np

ORDER = ("CAM_FRONT_LEFT", "CAM_FRONT", "CAM_FRONT_RIGHT")


class Panorama:
    def __init__(self, records, source_size=(960, 540), height=360, vfov_deg=(-22.0, 14.0)):
        """records: one sample record per channel (for calibration); source_size: decoded image size."""
        self.source_size = source_size
        sw, sh = source_size
        yaws, maps = [], []
        for channel in ORDER:
            r = records[channel]
            rot = np.asarray(r["sensor_to_ego"])[:3, :3]
            optical = rot[:, 2]
            yaws.append(np.arctan2(optical[1], optical[0]))
        span = []
        for channel, yaw in zip(ORDER, yaws):
            k = np.asarray(records[channel]["intrinsics"])
            half = np.arctan(records[channel]["width"] / (2 * k[0, 0]))
            span += [yaw - half, yaw + half]
        az_hi, az_lo = max(span), min(span)  # left (larger yaw) to right
        el_lo, el_hi = np.deg2rad(vfov_deg[0]), np.deg2rad(vfov_deg[1])
        width = int(round(height * (az_hi - az_lo) / (el_hi - el_lo)))
        az = az_hi - (np.arange(width) + .5) / width * (az_hi - az_lo)
        el = el_hi - (np.arange(height) + .5) / height * (el_hi - el_lo)
        az, el = np.meshgrid(az, el)
        ray = np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], -1)  # ego frame
        self.maps, self.weights = [], []
        for channel in ORDER:
            r = records[channel]
            rot = np.asarray(r["sensor_to_ego"])[:3, :3]
            k = np.asarray(r["intrinsics"]).copy()
            k[0] *= sw / r["width"]
            k[1] *= sh / r["height"]
            cam = ray @ rot  # ego ray in camera axes (translation ignored for distant scenery)
            z = cam[..., 2]
            uvw = cam @ k.T
            u = np.where(z > .05, uvw[..., 0] / np.maximum(z, 1e-6), -1).astype(np.float32)
            v = np.where(z > .05, uvw[..., 1] / np.maximum(z, 1e-6), -1).astype(np.float32)
            inside = (u >= 0) & (u < sw - 1) & (v >= 0) & (v < sh - 1)
            edge = np.minimum(np.minimum(u, sw - 1 - u) / (.08 * sw), 1)
            w = np.where(inside, np.clip(edge, 0, 1), 0).astype(np.float32)
            self.maps.append((u, v))
            self.weights.append(w)
        total = np.maximum(sum(self.weights), 1e-6)
        self.weights = [w / total for w in self.weights]
        self.valid = (sum(self.weights) > .5)
        self.size = (width, height)

    def compose(self, images):
        """images: RGB arrays (source_size) in ORDER; returns the panorama RGB uint8."""
        out = np.zeros((self.size[1], self.size[0], 3), np.float32)
        for (u, v), w, img in zip(self.maps, self.weights, images):
            warped = cv2.remap(img, u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
            out += warped.astype(np.float32) * w[..., None]
        out[~self.valid] = 255
        return np.clip(out, 0, 255).astype(np.uint8)
