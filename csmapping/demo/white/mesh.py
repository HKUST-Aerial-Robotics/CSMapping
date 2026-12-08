"""Depth-tested CPU renderer for the LiDAR mesh. NumPy and Numba are required."""

import numpy as np
from numba import njit


@njit(nogil=True)
def _raster(xy, z, faces, kinds, colors, alpha, atlas, uv, width, height):
    depth = np.full((height, width), np.inf, np.float32)
    rgb = np.zeros((height, width, 3), np.uint8)
    coverage = np.zeros((height, width), np.float32)
    for f in range(len(faces)):
        ia, ib, ic = faces[f]
        az, bz, cz = z[ia], z[ib], z[ic]
        if min(az, bz, cz) < .45:
            continue
        ax, ay = xy[ia]
        bx, by = xy[ib]
        cx, cy = xy[ic]
        if not (np.isfinite(ax) and np.isfinite(ay) and np.isfinite(bx) and
                np.isfinite(by) and np.isfinite(cx) and np.isfinite(cy)):
            continue
        x0 = max(0, int(np.floor(min(ax, bx, cx))))
        x1 = min(width - 1, int(np.ceil(max(ax, bx, cx))))
        y0 = max(0, int(np.floor(min(ay, by, cy))))
        y1 = min(height - 1, int(np.ceil(max(ay, by, cy))))
        if x1 < x0 or y1 < y0:
            continue
        denominator = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
        if abs(denominator) < .005:
            continue
        recip = 1 / denominator
        for py in range(y0, y1 + 1):
            for px in range(x0, x1 + 1):
                dx, dy = px + .5 - cx, py + .5 - cy
                a = ((by - cy) * dx + (cx - bx) * dy) * recip
                b = ((cy - ay) * dx + (ax - cx) * dy) * recip
                c = 1 - a - b
                if min(a, b, c) < -0.0001:
                    continue
                fa, fb, fc = a / az, b / bz, c / cz
                distance = 1 / (fa + fb + fc)
                if distance >= depth[py, px]:
                    continue
                depth[py, px] = distance
                if kinds[f] == 0 and atlas.shape[0] > 1:
                    u = (uv[ia, 0] * fa + uv[ib, 0] * fb + uv[ic, 0] * fc) * distance
                    v = (uv[ia, 1] * fa + uv[ib, 1] * fb + uv[ic, 1] * fc) * distance
                    u = min(atlas.shape[1] - 1.001, max(0., u))
                    v = min(atlas.shape[0] - 1.001, max(0., v))
                    ix, iy = int(u), int(v)
                    u, v = u - ix, v - iy
                    for channel in range(3):
                        top = atlas[iy, ix, channel] * (1 - u) + atlas[iy, ix + 1, channel] * u
                        bottom = atlas[iy + 1, ix, channel] * (1 - u) + atlas[iy + 1, ix + 1, channel] * u
                        rgb[py, px, channel] = int(top * (1 - v) + bottom * v + .5)
                else:
                    for channel in range(3):
                        rgb[py, px, channel] = int((colors[ia, channel] * fa + colors[ib, channel] * fb
                                                    + colors[ic, channel] * fc) * distance + .5)
                coverage[py, px] = (alpha[ia] * fa + alpha[ib] * fb + alpha[ic] * fc) * distance
    return rgb, coverage, depth


class StaticMesh:
    def __init__(self, asset):
        with np.load(asset) as data:
            self.vertices = data["vertices"]
            self.triangles = data["triangles"]
            self.colors = data["colors"]
            self.opacity = data["opacity"]
            self.face_kind = data["face_kind"]
            self.ground_origin = data["ground_origin"]
            self.ground_height = data["ground_height"]
            self.ground_valid = data["ground_valid"]
            self.ground_cell = float(data["ground_cell"])
            self.atlas = data["road_texture"] if "road_texture" in data else np.zeros((1, 1, 3), np.uint8)
            self.texture_origin = data["texture_origin"] if "texture_origin" in data else self.ground_origin
            self.texture_cell = float(data["texture_cell"]) if "texture_cell" in data else 1.0
        self.uv = (self.vertices[:, :2] - self.texture_origin) / self.texture_cell - .5

    def height_at(self, world_xy, default=0.0):
        """Bilinear road height in world metres, with a fallback outside measured support."""
        coordinates = (np.atleast_2d(world_xy) - self.ground_origin) / self.ground_cell - .5
        ix, iy = np.floor(coordinates).astype(np.int32).T
        h, w = self.ground_height.shape
        inside = (ix >= 0) & (iy >= 0) & (ix < w - 1) & (iy < h - 1)
        ix, iy = np.clip(ix, 0, w - 2), np.clip(iy, 0, h - 2)
        tx, ty = np.clip(coordinates - np.column_stack((ix, iy)), 0, 1).T
        g = self.ground_height
        road = (1 - tx) * (1 - ty) * g[iy, ix] + tx * (1 - ty) * g[iy, ix + 1]
        road += (1 - tx) * ty * g[iy + 1, ix] + tx * ty * g[iy + 1, ix + 1]
        valid = self.ground_valid
        inside &= valid[iy, ix] & valid[iy, ix + 1] & valid[iy + 1, ix] & valid[iy + 1, ix + 1]
        return np.where(inside, road, default)

    def draw(self, canvas, camera, origin=None, *, strength=1.0, fog_distance=None, terrain_only=False):
        """Composite the surface underneath overlays. Returns a world-metric depth buffer."""
        vertices = self.vertices if origin is None else self.vertices - np.asarray(origin)
        screen, depth = camera.project(vertices)
        faces = self.triangles[self.face_kind == 0] if terrain_only else self.triangles
        kinds = np.zeros(len(faces), np.uint8) if terrain_only else self.face_kind
        surface, coverage, depth_buffer = _raster(
            screen, depth, faces, kinds, self.colors, self.opacity, self.atlas, self.uv,
            canvas.shape[1], canvas.shape[0])
        valid = coverage > 0
        fog = 1.0 if fog_distance is None else .65 + .35 * np.exp(-depth_buffer[valid] / fog_distance)
        compositing = np.clip(strength * coverage[valid] * fog, 0, 1)[:, None]
        canvas[valid] = np.rint(canvas[valid] * (1 - compositing) + surface[valid] * compositing).astype(np.uint8)
        return depth_buffer
