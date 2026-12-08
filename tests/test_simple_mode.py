import numpy as np
import pytest


def test_link_joins_collinear_pieces_but_not_parallel_lines():
    from csmapping.mapping._links import link_line_clusters

    left = {(x, 0) for x in range(0, 20)}
    right = {(x, 0) for x in range(22, 42)}          # gap of 3 cells, same direction
    parallel = {(x, 3) for x in range(0, 20)}        # 3 cells beside "left"
    clusters = {"divider": {1: set(left), 2: set(right), 3: set(parallel)}, "ped_crossing": {1: {(0, 9)}, 2: {(2, 9)}}}
    linked = link_line_clusters(clusters, 3, ("divider", "boundary"))
    groups = sorted(len(g) for g in linked["divider"].values())
    assert groups == [20, 40]
    assert len(linked["ped_crossing"]) == 2  # crosswalks keep their own clusters


def test_bridge_mask_fills_only_short_interior_gaps():
    from csmapping.mapping._links import bridge_mask

    mask = [True, False, False, False, True, False, False, False, False, True, False]
    out = bridge_mask(mask, 3)
    assert out.tolist() == [True] * 5 + [False] * 4 + [True, False]


def test_mean_width_separates_thin_out_and_back_rings():
    from csmapping.mapping._links import mean_width

    square = np.array([[0, 0], [10, 0], [10, 10], [0, 10]], float)
    sliver = np.array([[0, 0], [20, 0], [20, .3], [0, .3]], float)
    assert mean_width(square) == pytest.approx(5.0)
    assert mean_width(sliver) < .5


def test_fold_merge_collapses_an_out_and_back_boundary_onto_its_detections():
    from csmapping.mapping.configuration import mapping_config
    from csmapping.single_session._simple import drop_short, merge_folds

    config = mapping_config("nuscenes", "maptrv2")
    x = np.linspace(0, 10, 41)
    out_and_back = np.concatenate([np.column_stack([x, np.zeros_like(x)]),
                                   np.column_stack([x[::-1], np.full_like(x, .8)])])
    detection = {"cls_name": "boundary", "geom": np.column_stack([x, np.full_like(x, .1)]), "confidence": .9}
    trajectory = [np.eye(4)] * 4
    rows = [{"cls_name": "boundary", "type": "vectorized", "geom": out_and_back},
            {"cls_name": "divider", "type": "vectorized", "geom": np.array([[0., 5.], [1.5, 5.]])}]
    merged = merge_folds(rows, [[detection]] * 4, trajectory, config)
    line = merged[0]["geom"]
    assert np.ptp(line[:, 0]) == pytest.approx(10, abs=.2)
    assert np.all(np.abs(line[:, 1] - .1) < .15)
    assert [r["cls_name"] for r in drop_short(merged)] == ["boundary"]


def test_simple_mode_runs_end_to_end(tmp_path):
    from csmapping.single_session.runner import run

    x = np.linspace(-12, 12, 25)
    frames, trajectory = [], []
    for k in range(6):
        pose = np.eye(4)
        pose[0, 3] = 2.0 * k
        trajectory.append(pose)
        frames.append([{"cls_name": "divider", "geom": np.column_stack([x, np.full_like(x, 1.5)]), "confidence": .9},
                       {"cls_name": "boundary", "geom": np.column_stack([x, np.full_like(x, -4.0)]), "confidence": .9}])
    result = run({"scene": {"trajectory": trajectory, "frames": frames}}, dataset="nuscenes", detector="maptrv2",
                 output_dir=tmp_path, geometry="simple")
    assert result["scene_results"]["scene"]["frames"] == 6
    assert (tmp_path / "maps.json").is_file()
