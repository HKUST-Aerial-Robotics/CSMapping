#!/usr/bin/env python3
"""Make small, deterministic CSMapping fixtures without dataset or model downloads."""

import argparse
import json
import pickle
from math import cos, radians
from pathlib import Path
from shutil import copyfile

import geopandas as gpd
import pyarrow as pa
import pyarrow.feather as feather
from shapely.geometry import LineString

CITY = "boston-seaport"
CONFIGS = Path(__file__).resolve().parents[1] / "configs"
ROTATION = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, separators=(",", ":")) + "\n")


def positions():
    return {
        "ped_crossing": [[(198, 197), (198, 203), (202, 203), (202, 197), (198, 197)]],
        "divider": [[(137, 200), (262, 200)]],
        "boundary": [[(137, 190), (262, 190)]],
    }


def local_elements(x, y):
    elements = {}
    for name, lines in positions().items():
        if name != "ped_crossing":
            elements[name] = [[(-12, lines[0][0][1] - y), (12, lines[0][-1][1] - y)]]
        elif abs(200 - x) < 10:
            elements[name] = [[(px - x, py - y) for px, py in lines[0]]]
    return elements


def vectors(elements):
    return [{"cls_name": name, "pts": points, "confidence_level": 0.95}
            for name, lines in elements.items() for points in lines]


def make_nuscenes(root):
    nusc = root / "nuscenes"
    boxes = {name: [] for name in (
        "polygon", "line", "node", "drivable_area", "road_segment", "road_block", "lane", "ped_crossing",
        "walkway", "stop_line", "carpark_area", "road_divider", "lane_divider", "traffic_light", "lane_connector",
    )}
    boxes.update(version="1.3", canvas_edge=[500, 400], arcline_path_3={}, connectivity={})

    def nodes(points):
        tokens = []
        for x, y in points:
            name = f"n-{len(boxes['node'])}"
            boxes["node"].append({"token": name, "x": x, "y": y})
            tokens.append(name)
        return tokens

    outer = nodes([(72, 98), (328, 98), (328, 302), (72, 302)])
    inner = nodes([(125.23, 186.23), (275.23, 186.23), (275.23, 190.23), (125.23, 190.23)])
    crossing = nodes(positions()["ped_crossing"][0][:-1])
    boxes["polygon"].extend([
        {"token": "street", "exterior_node_tokens": outer, "holes": [{"node_tokens": inner}]},
        {"token": "crosswalk", "exterior_node_tokens": crossing, "holes": []},
    ])
    boxes["road_segment"].append({"token": "road", "polygon_token": "street"})
    boxes["drivable_area"].append({"token": "drive", "polygon_tokens": ["street"]})
    boxes["lane"].append({"token": "lane", "polygon_token": "street",
                          "left_lane_divider_segments": [], "right_lane_divider_segments": []})
    boxes["ped_crossing"].append({"token": "crossing", "polygon_token": "crosswalk"})
    boxes["line"].append({"token": "divider", "node_tokens": nodes(positions()["divider"][0])})
    boxes["lane_divider"].append({"token": "lane-divider", "line_token": "divider"})
    boxes["arcline_path_3"]["lane"] = [{
        "start_pose": (126, 200, 0), "end_pose": (274, 200, 0), "shape": "LSL",
        "radius": 15, "segment_length": [0, 148, 0],
    }]
    write_json(nusc / "maps" / "expansion" / f"{CITY}.json", boxes)

    sd = nusc / "open_street_map"
    sd.mkdir(exist_ok=True)
    lat, lon = 42.33680, -71.05782
    road = LineString([(lon + x / (111_320 * cos(radians(lat))), lat + 200 / 111_132)
                       for x in (110, 290)])
    gpd.GeoDataFrame({"type": ["residential"]}, geometry=[road], crs="EPSG:4326").to_file(sd / f"{CITY}.shp")

    scenes, annotations, detections = [], [], []
    for session in range(3):
        name, scene = f"synthetic-scene-{session:02d}", f"synthetic-scene-token-{session:02d}"
        scenes.append({"name": name, "token": scene})
        for frame in range(12):
            token = f"{scene}-sample-{frame:03d}"
            x, y = 195 + 0.8 * frame, 199 + 0.3 * session
            marks = local_elements(x, y)
            annotations.append({"token": token, "scene_token": scene, "annotation": marks})
            detections.append({
                "sample_token": token, "scene_token": scene, "timestamp": (session * 100 + frame) * 500_000,
                "map_location": CITY, "lidar2global_rotation": ROTATION,
                "lidar2global_translation": [x, y, 1.5], "vectors": vectors(marks),
            })
    write_json(nusc / "v1.0-trainval" / "scene.json", scenes)
    write_json(nusc / "v1.0-test" / "scene.json", [])
    (root / "validation-ids.txt").write_text("".join(row["name"] + "\n" for row in scenes))
    write_json(root / "detectors" / "nuscmap_results.json", {"results": detections})
    with (root / "detectors" / "nuscenes_map_infos_temporal_all.pkl").open("wb") as stream:
        pickle.dump({"infos": annotations}, stream, protocol=pickle.HIGHEST_PROTOCOL)


def make_av2(root):
    log_id = "synthetic-av2-log"
    log = root / "argoverse2" / "sensor" / "val" / log_id
    times = [1_000_000_000 + step * 500_000_000 for step in range(6)]
    xs = [196.5 + 0.5 * step for step in range(len(times))]
    ys = [200.0] * len(times)
    zeros = [0.0] * len(times)
    write_json(log / "map" / "log_map_archive____SYNTHETIC_city.json", {})
    poses = pa.table({"timestamp_ns": times, "qx": zeros, "qy": zeros, "qz": zeros,
                      "qw": [1.0] * len(times), "tx_m": xs, "ty_m": ys, "tz_m": zeros})
    feather.write_feather(poses, log / "city_SE3_egovehicle.feather")
    rows = [{"sample_token": f"{log_id}_{time}", "vectors": vectors(local_elements(x, y))}
            for time, x, y in zip(times, xs, ys, strict=True)]
    write_json(root / "detectors" / "av2map_results.json", {"results": rows})
    write_json(root / "detectors" / "av2_gt_map_anns_val.json", {"GTs": rows})


def write_plans(root):
    for name in ("nuscenes-single", "av2-single", "nuscenes-crowdsourced"):
        file = f"prepare-{name}.toml"
        plan = root / file
        copyfile(CONFIGS / file, plan)
        text = plan.read_text()
        if name.startswith("nuscenes"):
            text = text.replace('"detectors/nuscenes_map_infos_temporal_all.pkl"]\ninputs',
                                '"detectors/nuscenes_map_infos_temporal_all.pkl", "--validation-ids", "validation-ids.txt"]\ninputs')
            text = text.replace('"detectors/nuscenes_map_infos_temporal_all.pkl"]\noutputs',
                                '"detectors/nuscenes_map_infos_temporal_all.pkl", "validation-ids.txt"]\noutputs')
        if name.endswith("crowdsourced"):
            text = text.replace('"--workers", "8"', '"--workers", "1"')
            text = text.replace('task = "regions"\nargs = [',
                                'task = "regions"\nargs = ["--min-region-frames", "30", "--min-region-sessions", "3", ')
            text = text.replace('task = "patches"\nargs = [', f'task = "patches"\nargs = ["--city", "{CITY}", ')
            text = text.replace('task = "splits"\nargs = []', 'task = "splits"\nargs = ["--val-count", "6"]')
        plan.write_text(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Create this new synthetic input directory")
    out = parser.parse_args().output
    out.mkdir(parents=True)
    make_nuscenes(out)
    make_av2(out)
    write_plans(out)


if __name__ == "__main__":
    main()
