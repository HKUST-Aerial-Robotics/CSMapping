import json
import pickle

import numpy as np
import pytest

from csmapping.single_session import run_dataset


def test_single_scene_uses_validation_view_and_native_dilated_iou(tmp_path):
    pytest.importorskip("open3d")
    element = {"cls_name": "divider", "geom": np.array([[-5.0, 0.0], [5.0, 0.0]])}

    class Dataset:
        def scene_ids(self, dataset, detector, *, split):
            assert (dataset, detector, split) == ("nuscenes", "maptrv2", "val")
            return ["scene-0004", "scene-0003"]

        def read_scene(self, dataset, detector, scene_id):
            assert (dataset, detector, scene_id) == ("nuscenes", "maptrv2", "scene-0003")
            return {"trajectory": [np.eye(4)], "frames": [[element]], "gt_frames": [[element]]}

    result = run_dataset(Dataset(), dataset="nuscenes", detector="maptrv2", output_dir=tmp_path, limit=1)
    assert list(result["scene_results"]) == ["scene-0003"]
    assert result["scene_results"]["scene-0003"]["frames"] == 1
    assert result["mean_stats"]["pred"]["divider_iou"] == pytest.approx(100.0)
    assert result["mean_stats"]["pred"]["miou"] == pytest.approx(100.0 / 3)
    assert result["mean_stats"]["mapping"]["divider_iou"] == pytest.approx(100.0)
    with (tmp_path / "maps.pkl").open("rb") as stream:
        maps = pickle.load(stream)
    assert {item["cls_name"] for item in maps["scene-0003"]} == {"divider"}
    assert json.loads((tmp_path / "metrics.json").read_text()) == result



def test_map_only_exports_portable_geometry(tmp_path):
    pytest.importorskip("open3d")
    from csmapping.single_session import run

    element = {"cls_name": "divider", "geom": np.array([[-5.0, 0.0], [5.0, 0.0]])}
    scene = {"trajectory": [np.eye(4)], "frames": [[element]]}
    result = run({"scene": scene}, dataset="nuscenes", detector="maptrv2", output_dir=tmp_path)
    assert result["mean_stats"] == {"pred": {}, "mapping": {}}
    with (tmp_path / "maps.pkl").open("rb") as stream:
        original = pickle.load(stream)["scene"]
    portable = json.loads((tmp_path / "maps.json").read_text())
    assert portable["coordinate_frame"] == "dataset-world"
    assert portable["units"] == "metres"
    assert portable["scenes"]["scene"] == [{**feature, "geom": feature["geom"].tolist()} for feature in original]


def test_topology_unwinds_a_crossing_without_losing_its_arms():
    pytest.importorskip("shapely")
    from shapely.geometry import LineString

    from csmapping.single_session._topology.planar import LineIndex, certify_planar, route

    original = [
        np.array([[-3.0, -2.0], [3.0, 2.0]]),
        np.array([[-3.0, 2.0], [3.0, -2.0]]),
    ]
    resolved = certify_planar(route(original, 0.40))
    shapes = [LineString(row) for row in resolved]
    assert all(shape.is_simple for shape in shapes)
    assert len(LineIndex(shapes).pairs("crosses")) == 0
    np.testing.assert_array_equal(np.sort(np.concatenate([row[[0, -1]] for row in resolved]), axis=0),
                                  np.sort(np.concatenate(original), axis=0))


def test_parallel_cleanup_uses_distinct_detections_to_protect_a_second_rail(monkeypatch):
    from csmapping.mapping.configuration import mapping_config
    from csmapping.single_session._topology import parallel

    def boundary(start, end, lateral):
        return {
            "cls_name": "boundary",
            "type": "vectorized",
            "geom": np.array([[start, lateral], [end, lateral]]),
        }

    def observe(fitted):
        return [{"cls_name": row["cls_name"], "geom": row["geom"], "confidence": .85}
                for row in fitted]

    main = boundary(0., 11., 0.)
    duplicate = boundary(9., 1., .57)
    other_road = boundary(1., 9., 3.1)
    fitted = [main, duplicate, other_road]
    trajectory = [np.eye(4)] * 4
    config = mapping_config("nuscenes", "maptrv2")

    # Exercise project/interpolate on the older Shapely API as well.
    for project in (parallel.line_locate_point, None):
        monkeypatch.setattr(parallel, "line_locate_point", project)
        single_observation = observe([main, other_road])
        consolidated = parallel.refine(fitted, [single_observation] * 4, trajectory, config)
        assert len(consolidated) == 2
        np.testing.assert_array_equal(consolidated[0]["geom"], main["geom"])
        np.testing.assert_array_equal(consolidated[1]["geom"], other_road["geom"])

        dual_observation = observe(fitted)
        protected = parallel.refine(fitted, [dual_observation] * 4, trajectory, config)
        assert len(protected) == len(fitted)
        for before, after in zip(fitted, protected, strict=True):
            np.testing.assert_array_equal(before["geom"], after["geom"])


def test_generic_edit_preserves_observed_crossings_and_ignores_label_names():
    from types import SimpleNamespace

    from shapely.geometry import LineString

    from csmapping.single_session._generic import refine_generic_map

    def run(name):
        geometries = [
            [[-5., 0.], [5., 0.]],
            [[0., -5.], [0., 5.]],
            [[8., -1.], [10., 1.], [8., 1.], [10., -1.]],
            [[8., 5.], [9., 5.], [9., 6.], [8., 6.], [8., 5.]],
        ]
        observed = [dict(cls_name=name, type="vectorized", confidence=.97, geom=np.asarray(xy))
                    for xy in geometries]
        spur = dict(cls_name=name, type="vectorized", geom=np.array([[-8., -7.], [-7.5, -7.8]]))
        poses = [np.eye(4)] * 7
        config = SimpleNamespace(dataset=SimpleNamespace(patch_size=(32., 32.), confid_thd=.5))
        result = refine_generic_map([*observed, spur], [observed] * 7, poses, config)

        assert [LineString(r["geom"]).wkt for r in result] == [LineString(xy).wkt for xy in geometries]
        assert LineString(result[0]["geom"]).crosses(LineString(result[1]["geom"]))
        assert not LineString(result[2]["geom"]).is_simple
        assert LineString(result[3]["geom"]).is_ring
        return [r["geom"] for r in result]

    for first, second in zip(run("contour"), run("unrelated-label"), strict=True):
        np.testing.assert_array_equal(first, second)
