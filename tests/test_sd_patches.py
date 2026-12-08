import numpy as np

from csmapping.preprocess.sd_patches import filter_patch_sd


def test_av2_filter_uses_road_and_preserves_raw_links():
    sample = {
        "city_name": "MIA",
        "hd_links": {"drivable_area": [np.array([[-49, -2], [49, -2], [49, 2], [-49, 2]])]},
        "sd_links": [
            {"pts_ego": np.array([[-49, 0], [49, 0]]), "type": "road"},
            {"pts_ego": np.array([[-49, 10], [49, 10]]), "type": "unsupported"},
        ],
    }
    result = filter_patch_sd(sample)
    assert len(result["filtered_sd_links"]) >= 196
    assert all(link["type"] == "road" for link in result["filtered_sd_links"])
    assert result["iou"] > 0.1
    assert "filtered_sd_links" not in sample
    np.testing.assert_array_equal(result["sd_links"][1]["pts_ego"], sample["sd_links"][1]["pts_ego"])


def test_low_overlap_keeps_truncated_links_but_drops_condition():
    sample = {
        "city_name": "MIA",
        "hd_links": {"drivable_area": [np.array([[-49, -49], [49, -49], [49, 49], [-49, 49]])]},
        "sd_links": [{"pts_ego": np.array([[0, 0], [1, 0]]), "type": "road"}],
    }
    result = filter_patch_sd(sample)
    assert result["truncated_sd_links"]
    assert result["filtered_sd_links"] == []
    assert 0 < result["iou"] < 0.1


def test_filter_checks_road_beyond_the_training_crop():
    sample = {
        "city_name": "MIA",
        "hd_links": {"drivable_area": [np.array([[60, -2], [90, -2], [90, 2], [60, 2]])]},
        "sd_links": [{"pts_ego": np.array([[61, 0], [89, 0]]), "type": "road"}],
    }
    result = filter_patch_sd(sample)
    assert result["truncated_sd_links"]
    assert result["truncated_sd_links"][0]["pts_ego"][0, 0] == 61
