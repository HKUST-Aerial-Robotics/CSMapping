"""Online vector-map association and fitting.

Adapted from VectorMapMerge (80897e6).
"""

from copy import deepcopy
from typing import Dict, List, Tuple

import numpy as np
from tqdm import tqdm

from ._fitting import LaneFitter
from ..geometry.poses import rotation_to_yaw
from ..geometry.windows import patch_to_box
from ._geometry import compute_length, interp_poly_r, rdp_simpl
from ._grid import SemGridMap
from .labels import Label2Name, Name2Label
from ._local_map import Element, LocalMap
from ._links import bridge_mask, link_line_clusters
from ._runtime import get_logger, timer


class LaneMapping:

    def __init__(self, cfg, name="default"):
        self.name = name

        self.cfg = deepcopy(cfg)
        self.logger = get_logger()

        self.fitter = LaneFitter(cfg=cfg)
        self.csm_map = LocalMap(self.cfg)
        self.sem_grid_map: SemGridMap = SemGridMap(self.cfg.grid_mapping)

        self.frames = []
        self.csm_maps = []
        self.sem_grid_maps = []

    def preprocess_frame(self, frame, ego2world):

        cls_geoms = {cls_name: [] for cls_name in self.cfg.dataset.cls_names}
        for geom_dict in frame:
            cls_name = geom_dict["cls_name"]
            if cls_name in self.cfg.dataset.cls_names:
                polyline = geom_dict["geom"][:, : self.cfg.dataset.code_size]
                if "confidence" not in geom_dict:
                    cls_geoms[cls_name].append(polyline)
                elif geom_dict["confidence"] > self.cfg.dataset.confid_thd:
                    cls_geoms[cls_name].append(polyline)

        frame = {
            "local_map": LocalMap(self.cfg, cls_geoms),
            "ego2world": (
                ego2world if isinstance(ego2world, np.ndarray) else ego2world.numpy()
            ),
        }

        # About 3 ms
        # remove the elements that are not in the class names
        local_map: LocalMap = frame["local_map"]
        labels_to_remove = set()
        for label, idx, element in local_map.iter_elements():
            if Label2Name[label] not in self.cfg.dataset.cls_names:
                labels_to_remove.add(label)
        for label in labels_to_remove:
            local_map.elements[label] = {}

        # For each map element, do rdp simplification
        for label, idx, element in local_map.iter_elements():
            simpl_poly_ind = rdp_simpl(
                element.points, threshold=self.cfg.polyline.rdp_eps
            )
            element.points = element.points[simpl_poly_ind]

        return frame

    def online_mapping(self, frame: Dict, ego2world: np.ndarray, fitting=False):

        frame = self.preprocess_frame(frame, ego2world)
        self.frames.append(frame)

        timer.tic("Rasterize Frame")
        self.rasterize_frame(frame)
        timer.toc("Rasterize Frame")

        # self.visualize_grid_map()

        # fitting the observations to polylines
        if fitting:
            association_stats = self.instance_association()
        else:
            association_stats = None

        # self.visualize_csm_map()

        return association_stats

    def instance_association(self):

        timer.tic("Associate Observations")
        clusters = self.sem_grid_map.clustering_efficient()
        # clusters = self.sem_grid_map.clustering()
        link_gap = getattr(self.cfg.fitting, "link_gap", 0)
        if link_gap > 0:
            clusters = link_line_clusters(clusters, link_gap, ("divider", "boundary"))

        # Filter out potential erroneous clusters
        if self.cfg.fitting.filter_cluster:
            clusters = self.filter_clusters(clusters)

        association_stats = self.associate_existing_observations(clusters)
        timer.toc("Associate Observations")

        # timer.tic("Fitting Map Elements")
        # self.fitting()
        # timer.toc("Fitting Map Elements")

        self.csm_maps.append(deepcopy(self.csm_map))
        self.sem_grid_maps.append(deepcopy(self.sem_grid_map))

        return association_stats

    def filter_clusters(self, clusters):
        # Filter out clusters with less than 5 points
        filtered_clusters = {}
        for cls_name, cls_clusters in clusters.items():
            filtered_clusters[cls_name] = {
                cluster_id: cluster
                for cluster_id, cluster in cls_clusters.items()
                if len(cluster)
                >= int(self.cfg.polyline.min_length / self.sem_grid_map.grid_size)
            }
        return filtered_clusters

    def rasterize_frame(self, frame):
        local_map: LocalMap = frame["local_map"].transform(frame["ego2world"])

        polylines = [elem.points for _, _, elem in local_map.iter_elements()]
        labels = [label for label, _, _ in local_map.iter_elements()]

        # get the box of BEV perception
        center = frame["ego2world"][:2, 3]
        yaw = rotation_to_yaw(frame["ego2world"][:3, :3], degrees=True)
        patch_size = self.cfg.dataset.patch_size
        box_patch = patch_to_box(center, patch_size, yaw)
        box_xy = np.array(box_patch.exterior.xy).T

        self.sem_grid_map.add_sem_frame(polylines, labels, box_xy)

    def associate_existing_observations(
        self, clusters: Dict[str, Dict[int, List[Tuple[int, int]]]]
    ):
        """
        Associate observations of all frames with existing clusters.
        Args:
            clusters (Dict[str, Dict[int, List[Tuple[int, int]]]]): Clustering result
                key: class name
                value: clusters of this class
                    key: cluster ID
                    value: all grid coordinates in the cluster
        """

        def find_shared_grids(
            poly_grids: List[Tuple[int, int]],
            cls_clusters: Dict[int, List[Tuple[int, int]]],
        ):
            # find the shared grids in the clusters
            shared_dict = {}
            for cluster_id, cluster in cls_clusters.items():
                for grid in poly_grids:
                    if grid in cluster:
                        shared_dict.setdefault(cluster_id, []).append(grid)
            return shared_dict

        # associate the observations to the clusters
        association = {
            cls_name: {
                "observations": [],
                "clusters": {
                    cluster_id: {
                        "grids": clusters[cls_name][cluster_id],
                        "original_polylines": [],
                        "truncated_polylines": [],
                    }
                    for cluster_id in clusters[cls_name]
                },
            }
            for cls_name in self.cfg.dataset.cls_names
            if cls_name in clusters
        }
        for frame in tqdm(self.frames, desc="Associate Observations", leave=False):
            pose: np.ndarray = frame["ego2world"]
            for label, idx, element in frame["local_map"].iter_elements():
                transformed_polyline = element.transform(pose).points
                # Interpolate at the grid size
                interp_transformed_polyline = interp_poly_r(
                    transformed_polyline, self.sem_grid_map.grid_size
                )
                # Get the occupied grid coordinates
                poly_grids = self.sem_grid_map.grid_type.world2grid_batch(
                    interp_transformed_polyline, self.sem_grid_map.grid_size
                )
                cls_name = Label2Name[label]
                if cls_name not in clusters:
                    continue

                # Get the grids each cluster shares with the current polyline
                shared_dict = find_shared_grids(poly_grids, clusters[cls_name])
                # all_shared_grids = len(sum(shared_dict.values(), []))
                # precision = all_shared_grids / len(poly_grids)
                # if precision < 0.5:
                #     continue
                for cluster_id, shared_grids in shared_dict.items():
                    # Truncate and simplify the polyline
                    truncated_polylines = []
                    if self.cfg.fitting.truncate_polyline == "span_truncator":
                        truncated_polylines = self.span_truncator(
                            interp_transformed_polyline, shared_grids
                        )
                    elif self.cfg.fitting.truncate_polyline == "continuous_truncator":
                        truncated_polylines = self.continuous_truncator(
                            interp_transformed_polyline, shared_grids
                        )
                    else:
                        truncated_polylines.append(transformed_polyline)

                    if len(truncated_polylines) == 0:
                        continue

                    association[cls_name]["clusters"][cluster_id][
                        "truncated_polylines"
                    ].extend(truncated_polylines)
                    association[cls_name]["clusters"][cluster_id][
                        "original_polylines"
                    ].append(transformed_polyline)

        for cls_name, cluster in association.items():
            for cluster_id, cluster_info in cluster["clusters"].items():
                truncated_polys = cluster_info["truncated_polylines"]
                if len(truncated_polys) == 0:
                    continue
                element = Element(self.cfg, truncated_polys[0], Name2Label[cls_name])
                element.add_observations(truncated_polys[1:])
                self.csm_map.add_element(element)

        return association

    def continuous_truncator(
        self,
        interp_polyline: np.ndarray,
        shared_grids: List[Tuple[int, int]],
    ):
        # Grid coordinates of the interpolated points
        grids = self.sem_grid_map.grid_type.world2grid_batch(
            interp_polyline, self.sem_grid_map.grid_size
        )

        # Mark which points fall in shared_grids
        shared_mask = [tuple(g) in shared_grids for g in grids]
        if not any(shared_mask):
            return []
        bridge_gap = getattr(self.cfg.fitting, "bridge_gap", 0)
        if bridge_gap > 0:
            # Cells crossed by a short bridged run count as shared along the whole observation.
            bridged = bridge_mask(shared_mask, bridge_gap)
            shared_grids = set(shared_grids) | {tuple(g) for g, keep in zip(grids, bridged) if keep}
            shared_mask = [tuple(g) in shared_grids for g in grids]

        segments = []
        current_segment = []

        # Iterate over all interpolated points
        for point, is_shared in zip(interp_polyline, shared_mask):
            if is_shared:
                current_segment.append(point)
            else:
                if current_segment:  # Close the current segment at a non-shared point
                    segments.append(np.array(current_segment))
                    current_segment = []

        # Close the last segment
        if current_segment:
            segments.append(np.array(current_segment))

        segments = [seg for seg in segments if len(seg) > 1]
        segments = [seg[rdp_simpl(seg, threshold=0.01)] for seg in segments]
        segments = [
            seg
            for seg in segments
            if compute_length(seg) > self.cfg.polyline.min_length
        ]

        return segments

    def span_truncator(
        self,
        interp_polyline: np.ndarray,
        shared_grids: List[Tuple[int, int]],
    ):
        # Grid coordinates of the interpolated points
        grids = self.sem_grid_map.grid_type.world2grid_batch(
            interp_polyline, self.sem_grid_map.grid_size
        )

        # Find the first and last points in shared_grids
        shared_mask = [tuple(g) in shared_grids for g in grids]
        if not any(shared_mask):
            return []

        # Truncate the interpolated polyline
        first_idx = shared_mask.index(True)
        last_idx = len(shared_mask) - 1 - shared_mask[::-1].index(True)
        truncated = interp_polyline[first_idx : last_idx + 1]

        # truncated = interp_polyline[shared_mask]

        # Simplify the polyline with RDP
        simplified_indices = rdp_simpl(truncated, threshold=0.01)
        truncated = truncated[simplified_indices]

        if len(truncated) < 2:
            return []

        total_length = np.sum(np.linalg.norm(np.diff(truncated, axis=0), axis=1))
        if total_length < self.cfg.polyline.min_length:
            return []

        return [truncated]

    def fitting(self):
        # self.visualize_csm_map()
        elem_to_remove = []
        for label, lelements in self.csm_map.elements.items():
            cls_name = Label2Name[label]
            is_points = False
            if cls_name == "ped_crossing" and (
                not getattr(self.cfg.fitting, "ped_cross_vectorized", True)
            ):
                is_points = True

            for idx, element in tqdm(
                lelements.items(), desc=f"Fitting {cls_name}", leave=False
            ):
                # if not (cls_name == "boundary" and idx == 0):
                # if not (cls_name == "divider" and idx == 14):
                # continue
                # timer.tic("Fitting one")
                # self.fitter.visualize_fit_plt([], element.observations)
                curve_list = self.fitter.fit_element(element)
                success = self.update_element(
                    curve_list, element.label, element.idx, is_points
                )
                # cost = timer.toc("Fitting one")
                # self.logger.info(f"Fitting {cls_name} {idx} cost: {cost:.2f}ms")
                if not success:
                    elem_to_remove.append((label, idx))

        for label, idx in elem_to_remove:
            self.csm_map.remove_element(label, idx)

    def update_element(self, curve_list, label, idx, is_points=False):
        if len(curve_list) == 0:
            return False
        if curve_list[0] is None or curve_list[0].shape[0] < 2:
            return False
        else:
            self.csm_map.elements[label][idx].geom_type = (
                "points" if is_points else "polyline"
            )
            self.csm_map.elements[label][idx].set_points(curve_list[0])
        if len(curve_list) > 1:
            for curve in curve_list[1:]:
                if curve is not None and curve.shape[0] > 1:
                    new_element = Element(
                        self.cfg,
                        curve,
                        label,
                        geom_type="points" if is_points else "polyline",
                    )
                    self.csm_map.add_element(new_element)
        return True

    def save_stats(self):
        """Compute and save map statistics.

        Returns:
            Dict: Statistics of observations (obs), the current map (csm_map), and the ground-truth map (gt_map)
        """
        # Initialize the result dict
        stats = {
            # Latest filtered observations
            "obs": {cls_name: [] for cls_name in self.cfg.dataset.cls_names},
            # Filtered observations at every step
            "all_observations": [],
            "merged_maps": [],
            "merged_grid_maps": [],
        }

        # Collect observations
        for label, idx, element in self.csm_map.iter_elements():
            cls_name = Label2Name[label]
            stats["obs"][cls_name].append(
                {"observations": element.observations, "gt_polyline": None}
            )

        # Save observations at every step
        for i, csm_map in enumerate(self.csm_maps):
            observations = {cls_name: [] for cls_name in self.cfg.dataset.cls_names}
            for label, idx, element in csm_map.iter_elements():
                cls_name = Label2Name[label]
                observations[cls_name].append(element.observations)
            stats["all_observations"].append(observations)

        # Save maps at every step
        for i, csm_map in enumerate(self.csm_maps):
            map_elements = []
            for label, idx, element in csm_map.iter_elements():
                cls_name = Label2Name[label]
                # Save the current map data
                if element.points.shape[0] > 1:
                    map_elements.append(
                        {
                            "cls_name": cls_name,
                            "geom": element.points,
                            "type": (
                                "vectorized"
                                if element.geom_type == "polyline"
                                else "points"
                            ),
                        }
                    )
            stats["merged_maps"].append(map_elements)

        # Save grid maps at every step
        for i, sem_grid_map in enumerate(self.sem_grid_maps):
            map_elements = []
            cls_points = sem_grid_map.to_worlds()
            if cls_points is not None:
                for cls_name, points in cls_points.items():
                    if cls_name == "background":
                        continue
                    map_elements.append(
                        {
                            "cls_name": cls_name,
                            "geom": points,
                            "type": "points",
                        }
                    )
            stats["merged_grid_maps"].append(map_elements)

        # stats["grid_map"] = self.sem_grid_map.to_worlds()
        # del stats["grid_map"]["background"]

        return stats


def fit_associated_map(frontend):
    """Run the native backend on the final frontend observation clusters."""
    config = frontend.cfg
    backend = LaneMapping(config, name=frontend.name)
    for name, clusters in frontend.save_stats()["all_observations"][-1].items():
        for observations in clusters:
            element = Element(config, observations[0], Name2Label[name])
            element.add_observations(observations[1:])
            backend.csm_map.add_element(element)
    backend.fitting()
    backend.csm_maps.append(backend.csm_map)
    return backend.save_stats()["merged_maps"][-1]
