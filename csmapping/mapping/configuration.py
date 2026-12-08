"""Reproduction settings for the four single-session detector and dataset pairs."""

from types import SimpleNamespace

from .labels import CLASSES

_BACKGROUND_WEIGHTS = {
    ("nuscenes", "maptrv2"): (0.1, 0.2, 0.2),
    ("nuscenes", "maptracker"): (0.3, 0.4, 0.4),
    ("av2", "maptrv2"): (0.6, 0.5, 0.4),
    ("av2", "maptracker"): (0.5, 0.4, 0.6),
}


def mapping_config(dataset, detector, *, geometry="paper"):
    weights = _BACKGROUND_WEIGHTS[dataset, detector]
    patch_size = (60, 30) if detector == "maptrv2" else (30, 60)
    grid_size = 0.2
    return SimpleNamespace(
        dataset=SimpleNamespace(patch_size=patch_size, code_size=2, cls_names=CLASSES, confid_thd=0.5),
        polyline=SimpleNamespace(min_length=0.3, rdp_eps=0.05),
        fitting=SimpleNamespace(
            cheb_nn_radius=1.5,
            rsp_res=0.2,
            grid=SimpleNamespace(size=grid_size + 0.01, anti_aliasing=True),
            truncate_polyline="continuous_truncator",
            noise_bound=1.0,
            ds_mtd="max_num_25000",
            cdtw=SimpleNamespace(resolution=0.5),
            filter_cluster=True,
            refine_use_knn=True,
            filter_using_grid=True,
            polyline=SimpleNamespace(initial_mtd="flow_map", p_mode="ref", match_mtd="knn"),
            polygon=SimpleNamespace(initial_mtd="hull", p_mode="polygon", match_mtd="cdtw",
                                    min_width=0.5 if geometry == "simple" else 0.0),
            # simple mode: join line pieces across <= 3 cells and bridge <= 3 missing samples
            link_gap=3 if geometry == "simple" else 0,
            bridge_gap=3 if geometry == "simple" else 0,
            simplify=SimpleNamespace(initial="rdp_0.02", observation="rdp_0.02"),
            max_cond_num=20,
            min_cond_num=1,
            cand_num=3,
        ),
        grid_mapping=SimpleNamespace(
            size=grid_size, anti_aliasing=True, voting_mtd="over_bg", bg_weight=dict(zip(CLASSES, weights, strict=True))
        ),
        eval=SimpleNamespace(kernel_size=3, patch_size=patch_size, grid_size=grid_size, anti_aliasing=False),
    )
