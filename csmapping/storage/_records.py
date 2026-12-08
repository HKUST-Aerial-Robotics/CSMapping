"""The typed Arrow records exchanged by the CSMapping preparation stages."""

import json

import numpy as np
import pyarrow as pa

TEXT = pa.string()
I64 = pa.int64()
F64 = pa.float64()
POINT = pa.list_(F64)
LINE = pa.list_(POINT)
POSES = pa.list_(LINE)
FEATURE = pa.struct([
    ("geom", LINE), ("cls_name", TEXT), ("type", TEXT), ("confidence", F64),
    ("attributes", TEXT),
])
FEATURE_FIELDS = tuple(field.name for field in FEATURE)
FEATURES = pa.list_(FEATURE)
PACKED_LINES = pa.struct([
    ("coords", pa.list_(F64)), ("offsets", pa.list_(pa.int32())),
    ("dims", pa.list_(pa.uint8())),
])
PACKED_LINKS = pa.struct([("lines", PACKED_LINES), ("types", pa.list_(TEXT))])

SCENE = pa.schema([
    ("scene_id", TEXT), ("split", TEXT),
    ("scene_name", TEXT), ("scene_token", TEXT), ("log_id", TEXT),
    ("map_location", TEXT), ("location", TEXT),
    ("timestamps", pa.list_(I64)), ("timestamp", pa.list_(I64)), ("trajectory", POSES),
    ("frames", pa.list_(FEATURES)), ("gt_frames", pa.list_(FEATURES)),
    ("merged_maps", pa.list_(FEATURES)), ("gt_merged_maps", pa.list_(FEATURES)),
    ("attributes", TEXT),
])
PATCH = pa.schema([
    ("patch_id", TEXT), ("city_name", TEXT), ("translation", POINT),
    ("yaw", F64), ("num_polylines", I64), ("max_pts_per_polyline", I64), ("iou", F64),
    ("hd_links", pa.list_(pa.struct([("class", TEXT), ("lines", PACKED_LINES)]))),
    ("sd_links", PACKED_LINKS), ("truncated_sd_links", PACKED_LINKS),
    ("filtered_sd_links", PACKED_LINKS), ("attributes", TEXT),
])
REGION = pa.schema([
    ("region_id", TEXT), ("center", POINT), ("location", TEXT),
    ("scene_names", pa.list_(TEXT)), ("scene_tokens", pa.list_(TEXT)),
    ("map_patch_size", POINT), ("map_image_size", pa.list_(I64)),
    ("sd_links", PACKED_LINKS), ("trajectories", POSES),
    ("sessions", pa.list_(pa.struct([("scene_name", TEXT), ("local_idx", pa.list_(I64))]))),
    ("gt_vectors", FEATURES), ("attributes", TEXT),
])
OBSERVATION = pa.schema([
    ("global_frame_id", I64), ("local_id", I64), ("scene_name", TEXT),
    ("travelled_scenes", pa.list_(TEXT)), ("ego2world", LINE), ("center", POINT),
    ("map_patch_size", POINT), ("map_image_size", pa.list_(I64)),
    ("frame", FEATURES), ("attributes", TEXT),
])
VECTORS = pa.schema([("region_id", TEXT), ("features", FEATURES)])
SPLIT = pa.schema([("patch_id", TEXT)])
REGION_ARRAYS = ("traj_image", "bev_image", "gt_image", "masked_gt_image")


def plain(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if hasattr(value, "detach"):
        return value.detach().cpu().tolist()
    raise TypeError(f"unsupported metadata value: {type(value).__name__}")


def attributes(data, known):
    extra = {key: value for key, value in data.items() if key not in known}
    return json.dumps(extra, sort_keys=True, default=plain) if extra else None


def decode_attrs(data, identifiers=()):
    restored = {
        key: value
        for key, value in data.items()
        if value is not None and key not in identifiers and key != "attributes"
    }
    if data.get("attributes"):
        restored.update(json.loads(data["attributes"]))
    return restored


def as_list(value):
    return value.tolist() if hasattr(value, "tolist") else value


def features(values):
    return [
        {
            **{key: as_list(feature[key]) for key in ("geom", "cls_name", "type", "confidence") if key in feature},
            "attributes": attributes(feature, FEATURE_FIELDS),
        }
        for feature in values
    ]


def decode_features(values):
    result = []
    for value in values:
        feature = decode_attrs(value)
        feature["geom"] = np.asarray(feature["geom"], dtype=np.float64)
        result.append(feature)
    return result


def pack_lines(lines):
    if not len(lines):
        return {"coords": [], "offsets": [0], "dims": []}
    arrays = [np.asarray(line, dtype=np.float64) for line in lines]
    offsets = np.cumsum([0, *(array.size for array in arrays)], dtype=np.int32)
    dims = [array.shape[-1] if array.ndim == 2 else 0 for array in arrays]
    return {
        "coords": np.concatenate([array.ravel() for array in arrays]),
        "offsets": offsets,
        "dims": dims,
    }


def unpack_lines(lines):
    coords = np.asarray(lines["coords"], dtype=np.float64)
    offsets = lines["offsets"]
    return [
        coords[offsets[index]:offsets[index + 1]].reshape(-1, dims)
        if dims else coords[offsets[index]:offsets[index + 1]]
        for index, dims in enumerate(lines["dims"])
    ]


def unpack_arrow_lines(lines):
    coords = lines["coords"].values.to_numpy(zero_copy_only=True)
    offsets = lines["offsets"].values.to_numpy(zero_copy_only=True)
    dims = lines["dims"].values.to_pylist()
    if dims and len(set(dims)) == 1 and dims[0] and np.all(np.diff(offsets) == offsets[1]):
        # Fixed-size road segments dominate training rows. Split a single view
        # instead of converting each nested Arrow scalar to a Python float.
        return list(coords.reshape(len(dims), -1, dims[0]))
    return [
        coords[start:end].reshape(-1, dim) if dim else coords[start:end]
        for start, end, dim in zip(offsets[:-1], offsets[1:], dims, strict=True)
    ]


def pack_links(links):
    return {
        "lines": pack_lines([link["pts_ego"] for link in links]),
        "types": [link.get("type") for link in links],
    }


def unpack_links(links):
    return [
        {"pts_ego": coords, **({"type": name} if name is not None else {})}
        for coords, name in zip(unpack_lines(links["lines"]), links["types"], strict=True)
    ]


def encode_scene(scene_id, sample, split):
    keys = ("scene_name", "scene_token", "log_id", "map_location", "location",
            "timestamps", "timestamp")
    row = {key: as_list(sample[key]) for key in keys if key in sample}
    row.update(scene_id=scene_id, split=split)
    if "trajectory" in sample:
        row["trajectory"] = [as_list(pose) for pose in sample["trajectory"]]
    for key in ("frames", "gt_frames", "merged_maps", "gt_merged_maps"):
        if key in sample:
            row[key] = [features(frame) for frame in sample[key]]
    row["attributes"] = attributes(sample, (*SCENE.names, "file_path"))
    return row


def decode_scene(row):
    sample = decode_attrs(row, ("scene_id", "split"))
    for key in ("frames", "gt_frames", "merged_maps", "gt_merged_maps"):
        if key in sample:
            sample[key] = [decode_features(frame) for frame in sample[key]]
    if "trajectory" in sample:
        sample["trajectory"] = [np.asarray(pose, dtype=np.float64) for pose in sample["trajectory"]]
    return sample


def encode_patch(patch_id, sample):
    row = {
        key: as_list(sample[key])
        for key in ("city_name", "translation", "yaw", "num_polylines", "max_pts_per_polyline", "iou")
        if key in sample
    }
    row["patch_id"] = patch_id
    row["hd_links"] = [
        {"class": name, "lines": pack_lines(lines)} for name, lines in sample["hd_links"].items()
    ]
    for key in ("sd_links", "truncated_sd_links", "filtered_sd_links"):
        if key in sample:
            row[key] = pack_links(sample[key])
    row["attributes"] = attributes(sample, (*PATCH.names, "file_path"))
    return row


def decode_patch_batch(batch, index, columns=None):
    sample = {}
    for field in batch.schema.names:
        if columns is not None and field not in columns and field != "attributes":
            continue
        cell = batch[field][index]
        if not cell.is_valid:
            continue
        if field == "hd_links":
            sample[field] = {
                item["class"].as_py(): unpack_arrow_lines(item["lines"])
                for item in cell.values
            }
        elif field in ("sd_links", "truncated_sd_links", "filtered_sd_links"):
            sample[field] = [
                {"pts_ego": coords, **({"type": name} if name is not None else {})}
                for coords, name in zip(
                    unpack_arrow_lines(cell["lines"]), cell["types"].values.to_pylist(), strict=True
                )
            ]
        elif field == "translation":
            sample[field] = cell.values.to_numpy(zero_copy_only=True)
        elif field == "attributes":
            sample.update({k: v for k, v in json.loads(cell.as_py()).items() if columns is None or k in columns})
        else:
            sample[field] = cell.as_py()
    return sample


def encode_region(region_id, sample):
    row = {
        key: as_list(sample[key])
        for key in ("center", "location", "map_patch_size", "map_image_size", "scene_names",
                    "scene_tokens", "sessions")
        if key in sample
    }
    row["region_id"] = region_id
    if "sd_links" in sample:
        row["sd_links"] = pack_links(sample["sd_links"])
    if "trajectories" in sample:
        row["trajectories"] = [as_list(line) for line in sample["trajectories"]]
    if "gt_vectors" in sample:
        row["gt_vectors"] = features(sample["gt_vectors"])
    row["attributes"] = attributes(sample, (*REGION.names, *REGION_ARRAYS, "file_path"))
    return row


def decode_region(row):
    sample = decode_attrs(row, ("region_id",))
    for key in ("map_patch_size", "map_image_size"):
        if key in sample:
            sample[key] = tuple(sample[key])
    if "trajectories" in sample:
        sample["trajectories"] = [np.asarray(line, dtype=np.float64) for line in sample["trajectories"]]
    if "sd_links" in sample:
        sample["sd_links"] = unpack_links(sample["sd_links"])
    if "gt_vectors" in sample:
        sample["gt_vectors"] = decode_features(sample["gt_vectors"])
    return sample


def encode_observation(index, sample):
    row = {
        key: as_list(sample[key])
        for key in OBSERVATION.names
        if key in sample and key not in ("frame", "attributes")
    }
    if row.get("global_frame_id", index) != index:
        raise ValueError(f"expected observation {index}, received {row['global_frame_id']}")
    row["global_frame_id"] = index
    if "frame" in sample:
        row["frame"] = features(sample["frame"])
    row["attributes"] = attributes(sample, (*OBSERVATION.names, "obs_image", "file_path"))
    return row


def decode_observation(row):
    sample = decode_attrs(row)
    for key in ("map_patch_size", "map_image_size"):
        if key in sample:
            sample[key] = tuple(sample[key])
    if "ego2world" in sample:
        sample["ego2world"] = np.asarray(sample["ego2world"], dtype=np.float64)
    if "frame" in sample:
        sample["frame"] = decode_features(sample["frame"])
    return sample
