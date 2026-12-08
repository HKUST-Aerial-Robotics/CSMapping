import numpy as np
import pytest

from csmapping.storage import CanonicalDataset, CanonicalWriter


def test_observation_publish_resumes_without_rewriting(tmp_path):
    writer = CanonicalWriter(tmp_path, source_signature="trusted-source")
    row = {"global_frame_id": 23, "obs_image": np.ones((5, 4, 4), dtype=np.float32)}
    with pytest.raises(ValueError, match="expected observation"):
        writer.write_observations("000", [row], frame_ids=[21], mode="final")
    assert not (tmp_path / "observations" / "000").exists()

    path = writer.write_observations("000", [row], frame_ids=[23], mode="final")
    before = {item.name: item.stat().st_mtime_ns for item in path.iterdir()}
    writer.write_observations("000", [row], frame_ids=[23], mode="final")
    assert before == {item.name: item.stat().st_mtime_ns for item in path.iterdir()}

    reader = CanonicalDataset(tmp_path)
    assert reader.observation_frame_ids("000") == [23]
    assert reader.read_observation("000", -1)["global_frame_id"] == 23
    np.testing.assert_array_equal(reader.read_observation("000")["obs_image"], row["obs_image"])
    assert reader.verify() == {"observations": 1}

    with pytest.raises(ValueError, match="source changed"):
        CanonicalWriter(tmp_path, source_signature="new-source").write_observations(
            "000", [row], frame_ids=[23], mode="final"
        )
    (path / "images.h5").write_bytes(b"interrupted")
    with pytest.raises(ValueError, match="size-mismatched"):
        writer.write_observations("000", [row], frame_ids=[23], mode="final")


def test_patch_projection_and_scene_validation_view(tmp_path):
    writer = CanonicalWriter(tmp_path)
    geom = np.array([[1.25, 2.5], [3.75, 4.0]], dtype=np.float64)
    feature = {"geom": geom, "cls_name": "divider", "type": "LineString", "confidence": 0.4}
    scene = {"trajectory": [np.eye(4)], "frames": [[feature]], "gt_frames": [[]]}
    writer.write_scenes(
        "nuscenes", "maptrv2", [("scene-001", scene), ("scene-002", scene)],
        split_by_id={"scene-001": "train", "scene-002": "val"},
    )
    sample = {
        "city_name": "test-city",
        "translation": np.array([0.0, 0.0]),
        "hd_links": {"divider": [geom]},
        "filtered_sd_links": [{"pts_ego": geom, "type": "road"}],
        "file_path": "/home/example/nonportable.pkl",
    }
    writer.write_patches("nuscenes", "test-city", [("00001", sample)])
    writer.write_patch_split("nuscenes", "train", ["test-city/00001"])
    reader = CanonicalDataset(tmp_path)
    assert reader.scene_ids("nuscenes", "maptrv2", "val") == ["scene-002"]
    np.testing.assert_array_equal(
        reader.read_scene("nuscenes", "maptrv2", "scene-002")["frames"][0][0]["geom"], geom
    )
    assert reader.patch_ids("nuscenes", "train") == ["test-city/00001"]
    projected = reader.read_patch(
        "nuscenes", "test-city/00001", columns=("city_name", "filtered_sd_links")
    )
    assert set(projected) == {"city_name", "filtered_sd_links"}
    np.testing.assert_array_equal(projected["filtered_sd_links"][0]["pts_ego"], geom)
    assert "file_path" not in reader.read_patch("nuscenes", "test-city/00001")
    key, position = next(reader.patch_positions("nuscenes"))
    assert key == "test-city/00001"
    np.testing.assert_array_equal(position, sample["translation"])


def test_full_observation_archive_random_access(tmp_path):
    rows = [
        {"global_frame_id": i * 2, "obs_image": np.full((5, 4, 4), i, dtype=np.float32)}
        for i in range(41)
    ]
    CanonicalWriter(tmp_path).write_observations("000", rows)
    data = CanonicalDataset(tmp_path)
    assert data.observation_count("000") == 41
    for index in [0, 31, 32, -1]:
        actual = data.read_observation("000", index)
        assert actual["global_frame_id"] == rows[index]["global_frame_id"]
        np.testing.assert_array_equal(actual["obs_image"], rows[index]["obs_image"])


def test_patch_batch_option_preserves_existing_layout(tmp_path):
    def patches(city):
        return [
            (f"{i:05d}", {"city_name": city, "translation": np.array([i, 0.0]), "hd_links": {}})
            for i in range(35)
        ]

    CanonicalWriter(tmp_path).write_patches("nuscenes", "standard", patches("standard"))
    small = CanonicalWriter(tmp_path, patch_batch_size=8)
    small.write_patches("nuscenes", "compact", patches("compact"))

    reader = CanonicalDataset(tmp_path)
    for city in ("standard", "compact"):
        for index in (0, 7, 8, 31, 32, 34):
            row = reader.read_patch("nuscenes", f"{city}/{index:05d}", columns=("translation",))
            np.testing.assert_array_equal(row["translation"], [index, 0.0])
    assert reader.verify() == {"patches": 70}
    with pytest.raises(ValueError, match="existing patch shard has a different batch size"):
        small.write_patches("nuscenes", "standard", patches("standard"))
