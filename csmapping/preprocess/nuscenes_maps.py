"""Indexed clipping of nuScenes HD and OSM SD linework.

Map layer and polygon clipping conventions follow CSM-Devkit 4a85122.
"""

import numpy as np
from nuscenes.map_expansion.map_api import NuScenesMap
from shapely import affinity, ops
from shapely.geometry import LinearRing, LineString, MultiPoint, box
from shapely.strtree import STRtree


from ..geometry.windows import patch_to_box


ORIGINS = {
    "boston-seaport": (42.33680, -71.05782),
    "singapore-onenorth": (1.28813, 103.784750),
    "singapore-hollandvillage": (1.29928, 103.78217),
    "singapore-queenstown": (1.27813, 103.76741),
}
ROAD_TYPES = frozenset(("trunk", "primary", "secondary", "tertiary", "unclassified", "residential",
                        "trunk_link", "primary_link", "secondary_link", "road"))


def patch_box(center, shape, yaw=0):
    return patch_to_box(center, shape, yaw)


def parts(geometry, types):
    if not geometry.is_empty:
        if geometry.geom_type in types:
            yield geometry
        elif hasattr(geometry, "geoms"):
            for element in geometry.geoms:
                yield from parts(element, types)


class Index:
    def __init__(self, geoms):
        self.geoms = [g for g in geoms if not g.is_empty and g.is_valid]
        self.tree = STRtree(self.geoms) if self.geoms else None
        self.position = {id(g): i for i, g in enumerate(self.geoms)}

    def candidates(self, region):
        if self.tree is None:
            return
        indices = (int(item) if isinstance(item, (np.integer, int)) else self.position[id(item)]
                   for item in self.tree.query(region))
        for i in sorted(indices):
            shape = self.geoms[i]
            if shape.intersects(region):
                yield shape


def to_local(geometry, center, yaw):
    x, y = center
    return affinity.translate(affinity.rotate(geometry, -yaw, origin=(x, y)), -x, -y)


def east_north(lonlat, origin):
    def ecef(latitude, longitude):
        lat, lon = np.radians(latitude), np.radians(longitude)
        a2, b2 = 6378137.0**2, 6356752.314245**2
        scale = 1.0 / np.sqrt(a2*np.cos(lat)**2 + b2*np.sin(lat)**2)
        return np.stack((a2*scale*np.cos(lat)*np.cos(lon), a2*scale*np.cos(lat)*np.sin(lon),
                         b2*scale*np.sin(lat)), axis=-1)

    lat, lon = np.radians(origin)
    east = (-np.sin(lon), np.cos(lon), 0)
    north = (-np.sin(lat)*np.cos(lon), -np.sin(lat)*np.sin(lon), np.cos(lat))
    return (ecef(lonlat[:, 1], lonlat[:, 0]) - ecef(*origin)) @ np.array((east, north)).T


class NuscMap:
    def __init__(self, raw_root, city, sd_root=None):
        self.map = NuScenesMap(dataroot=str(raw_root), map_name=city)
        self.layers = {
            key: Index(self.map.extract_line(item["line_token"]) for item in getattr(self.map, key))
            for key in ("road_divider", "lane_divider")
        }
        for key in ("lane", "road_segment", "ped_crossing", "drivable_area"):
            self.layers[key] = Index(self._polygon(item) for item in getattr(self.map, key))
        points = [np.asarray(poly.exterior.coords) for poly in self.layers["road_segment"].geoms]
        self.boundary = MultiPoint(np.concatenate(points)).convex_hull
        self.sd = None
        if sd_root is not None:
            import geopandas as gpd

            roads = gpd.read_file(sd_root / f"{city}.shp")
            self.sd = Index(LineString(east_north(np.asarray(geo.coords), ORIGINS[city]))
                            for geo in roads.loc[roads["type"].isin(ROAD_TYPES), "geometry"])

    def _polygon(self, item):
        if "polygon_token" in item:
            return self.map.extract_polygon(item["polygon_token"])
        return ops.unary_union([self.map.extract_polygon(token) for token in item["polygon_tokens"]])

    def hd_links(self, center, shape, yaw=0, include_drivable=False):
        region = patch_box(center, shape, yaw)

        def clip(layer):
            return [to_local(item.intersection(region), center, yaw)
                    for item in self.layers[layer].candidates(region)]

        lines = ("LineString", "LinearRing")
        divider = [np.asarray(line.coords) for element in clip("road_divider") + clip("lane_divider")
                   for line in parts(element, lines)]
        half_height, half_width = np.asarray(shape) / 2
        inset = box(-half_width+0.2, -half_height+0.2, half_width-0.2, half_height-0.2)

        def outlines(geometry):
            polygons = list(parts(geometry, ("Polygon",)))
            rings = [(poly.exterior, False) for poly in polygons]
            rings += [(ring, True) for poly in polygons for ring in poly.interiors]
            result = []
            for ring, ccw in rings:
                if ring.is_ccw != ccw:
                    ring = LinearRing(list(ring.coords)[::-1])
                clipped = ring.intersection(inset)
                if clipped.geom_type == "MultiLineString":
                    clipped = ops.linemerge(clipped)
                result.extend(np.asarray(line.coords) for line in parts(clipped, lines))
            return result

        roads = ops.unary_union([ops.unary_union(clip(layer)) for layer in ("road_segment", "lane")])
        result = {"divider": divider, "ped_crossing": outlines(ops.unary_union(clip("ped_crossing"))),
                  "boundary": outlines(roads)}
        if include_drivable:
            drivable = ops.unary_union(clip("drivable_area"))
            result["drivable_area"] = [np.asarray(line.coords) for poly in parts(drivable, ("Polygon",))
                                        for line in parts(poly.boundary, lines)]
        return result

    def sd_links(self, center, shape, yaw=0):
        if self.sd is None:
            return []
        area = patch_box(center, shape, yaw)
        output = []
        for road in self.sd.candidates(area):
            geometry = to_local(road.intersection(area), center, yaw)
            lines = [np.asarray(line.coords) for line in parts(geometry, ("LineString",))]
            if lines:
                output.append({"pts_ego": np.concatenate(lines), "type": "road"})
        return output
