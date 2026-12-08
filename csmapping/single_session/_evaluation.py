"""Project local observations and final global maps into each keyframe."""

from collections import defaultdict

import numpy as np

from ..geometry.poses import se32se2, se3_inv
from ._metrics import evaluate_segmentation
from ..mapping._raster import proj_points_to_image, proj_polys_to_image


def _project_vectors(vectors, settings):
    return proj_polys_to_image(vectors, settings.patch_size, settings.grid_size, settings.anti_aliasing)


def _frame_images(frame, config):
    vectors = defaultdict(list)
    for element in frame:
        if "confidence" not in element or element["confidence"] >= config.dataset.confid_thd:
            vectors[element["cls_name"]].append(element["geom"][:, :2])
    return {name: _project_vectors(vectors[name], config.eval) for name in config.dataset.cls_names}


def _map_images(vector_map, ego_pose, config):
    world_to_ego = se32se2(se3_inv(ego_pose))
    settings = config.eval
    images = {name: _project_vectors([], settings) for name in config.dataset.cls_names}
    for element in vector_map:
        geom = element["geom"][:, :2]
        transformed = np.dot(world_to_ego[:2, :2], geom.T).T + world_to_ego[:2, 3]
        name = element["cls_name"]
        if element["type"] == "vectorized":
            images[name] = proj_polys_to_image(
                [transformed], settings.patch_size, settings.grid_size, settings.anti_aliasing, images[name]
            )
        elif element["type"] == "points":
            images[name] = proj_points_to_image(transformed, settings.patch_size, settings.grid_size, images[name])
        else:
            raise ValueError(f"Unknown map element type {element['type']}")
    return images


def evaluate_scene(scene, trajectory, vector_map, config):
    scores = {method: defaultdict(list) for method in ("pred", "mapping")}
    for frame, gt, ego in zip(scene["frames"], scene["gt_frames"], trajectory, strict=True):
        truth = _frame_images(gt, config)
        methods = {"pred": _frame_images(frame, config), "mapping": _map_images(vector_map, ego, config)}
        for method, prediction in methods.items():
            for name in config.dataset.cls_names:
                for metric, value in evaluate_segmentation(prediction[name], truth[name], config.eval.kernel_size).items():
                    scores[method][f"{name}_{metric}"].append(value)
    return scores
