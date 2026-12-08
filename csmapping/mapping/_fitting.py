"""Class-specific vector-map fitting.

Adapted from VectorMapMerge (80897e6).
"""

from typing import List

import numpy as np
from shapely.geometry import LineString

from ._chebyshev import RobustChebyshevApprox
from ._geometry import (compute_length, concave_hull_shapely, convex_hull_shapely, interp_poly_r, rdp_simpl,
                        voxel_downsample)
from ._grid import GridFlowMap, GridMap
from ._links import mean_width
from .labels import Label2Name
from ._local_map import Element
from ._raster import find_pixels_in_buffered_polyline
from ._runtime import get_logger, timer


class LaneFitter(object):

    def __init__(self, cfg):
        self.cfg = cfg
        self.ped_cross_vectorized = getattr(cfg.fitting, "ped_cross_vectorized", True)
        self.logger = get_logger()
        self.name2method = {
            "divider": self.fit_divider,  # fit_polyline, fit_points
            "boundary": self.fit_boundary,  # fit_cdtw
            "ped_crossing": self.fit_ped_crossing,  # fit_concave
        }

    def fit_element(self, element: Element) -> List[np.ndarray]:
        if not element.need_fitting():
            return [element.points]
        observations = element.observations
        name = Label2Name[element.label]
        if len(observations) == 1:
            return observations

        curves = self.name2method[name](observations)
        return curves

    def fit_divider(self, observations):
        timer.tic("fit_divider")
        if len(observations) == 0:
            return []

        p_mode = self.cfg.fitting.polyline.p_mode
        initial_mtd = self.cfg.fitting.polyline.initial_mtd
        match_mtd = self.cfg.fitting.polyline.match_mtd

        poly_candidates = self.fit_polyline(
            observations, p_mode, initial_mtd, match_mtd
        )

        if len(poly_candidates) == 0:
            return []

        # use grid map to select the best polyline
        best_poly, grid_map = self.select_best_polyline(poly_candidates, observations)

        # refine by ref+knn
        if self.cfg.fitting.refine_use_knn and (p_mode != "ref" and match_mtd != "knn"):
            curve_approx = self.get_curve_approx()
            # self.visualize_fit_plt([best_poly], observations)
            poly_candidates = curve_approx.robust_fit(
                observations,
                initial_curve=best_poly,
                p_mode="ref",
                match_mtd="knn",
            )
            best_poly, grid_map = self.select_best_polyline(
                poly_candidates, observations, grid_map
            )

        if self.cfg.fitting.filter_using_grid:
            best_poly = self.filter_using_grid_map(best_poly, grid_map)

        timer.toc("fit_divider")

        return [best_poly]

    def fit_boundary(self, observations):
        timer.tic("fit_boundary")
        if len(observations) == 0:
            return []

        # from time import perf_counter
        # t1 = perf_counter()
        grid_map = GridMap(self.cfg.fitting.grid)
        grid_map.add_polylines(observations)
        # t2 = perf_counter()
        # self.logger.info(f"add_polylines time: {t2 - t1:.4f}s")

        polylines = self.fit_polyline(
            observations, p_mode="ref", initial_mtd="flow_map", match_mtd="knn"
        )
        metric_poly = [self.compute_score(poly, grid_map) for poly in polylines]
        recall_poly = [m["recall"] for m in metric_poly]
        precision_poly = [m["precision"] for m in metric_poly]
        iou_poly = [m["iou"] for m in metric_poly]

        # t3 = perf_counter()
        # self.logger.info(f"fit_polyline time: {t3 - t2:.4f}s")

        # self.logger.info(
        #     f"recall: {np.max(recall_poly)}, precision: {np.max(precision_poly)}"
        # )
        # self.visualize_fit_plt(polylines, observations, title="Initial Polylines")

        if (
            len(polylines) > 0
            and np.max(iou_poly)
            > 0.49  # 0.49 is the default threshold for boundary fitting
        ):
            # print(f"recall: {np.max(recall_poly)}, precision: {np.max(precision_poly)}")
            return [polylines[np.argmax(recall_poly)]]

        polygons = self.fit_polygon(
            observations,
            self.cfg.fitting.polygon.p_mode,
            self.cfg.fitting.polygon.match_mtd,
        )
        min_width = getattr(self.cfg.fitting.polygon, "min_width", 0.0)
        if min_width > 0:
            # A hull ring thinner than this traces an open line out and back; it is not a road edge.
            polygons = [poly for poly in polygons if poly is not None and mean_width(poly) >= min_width]
        metric_polyg = [self.compute_score(poly, grid_map) for poly in polygons]
        # t4 = perf_counter()
        # self.logger.info(f"fit_polygon time: {t4 - t3:.4f}s")

        # use grid map to select the best polyline
        poly_candidates = polylines + polygons

        if len(poly_candidates) == 0:
            return []

        ious = [m["iou"] for m in metric_poly] + [m["iou"] for m in metric_polyg]
        best_idx = np.argmax(ious)
        timer.toc("fit_boundary")

        # self.visualize_candidates(poly_candidates, observations, ious)
        # self.visualize_fit_plt(
        #     [poly_candidates[best_idx]], observations, title="Initial Polygons"
        # )

        # refine by ref+knn
        if self.cfg.fitting.refine_use_knn:
            best_poly = poly_candidates[best_idx]
            curve_approx = self.get_curve_approx()
            poly_candidates = curve_approx.robust_fit(
                observations,
                initial_curve=best_poly,
                p_mode="ref",
                match_mtd="knn",
            )
            best_poly, grid_map = self.select_best_polyline(
                poly_candidates, observations, grid_map
            )
        else:
            best_poly = poly_candidates[best_idx]

        if self.cfg.fitting.filter_using_grid:
            best_poly = self.filter_using_grid_map(best_poly, grid_map)

        # t5 = perf_counter()
        # self.logger.info(f"refine time: {t5 - t4:.4f}s")

        return [best_poly]

    def rasterized_points(self, observations):
        """
        Rasterize the point observations and return the gridded points.

        Adds the observed points to a grid map, then extracts discrete
        world-frame points from the grid map as the fitting result.

        Args:
            observations: input point observations

        Returns:
            list: a single rasterized point array
        """
        if len(observations) == 0:
            return []

        grid_map = GridMap(self.cfg.fitting.grid)
        grid_map.add_polylines(observations)

        grid_points = grid_map.to_worlds()

        return [grid_points]

    def fit_ped_crossing(self, observations):
        timer.tic("fit_ped_crossing")
        if len(observations) == 0:
            return []

        if not self.ped_cross_vectorized:
            return self.rasterized_points(observations)

        poly_candidates = self.fit_polygon(observations, "ref", "knn")

        if len(poly_candidates) == 0:
            return []

        # use grid map to select the best polyline
        best_poly, grid_map = self.select_best_polyline(poly_candidates, observations)
        timer.toc("fit_ped_crossing")

        # refine by ref+knn
        # if self.cfg.fitting.refine_use_knn:
        #     curve_approx = self.get_curve_approx()
        #     poly_candidates = curve_approx.robust_fit(
        #         observations,
        #         initial_curve=best_poly,
        #         p_mode="ref",
        #         match_mtd="knn",
        #     )
        #     best_poly, grid_map = self.select_best_polyline(
        #         poly_candidates, observations, grid_map
        #     )

        if self.cfg.fitting.filter_using_grid:
            best_poly = self.filter_using_grid_map(best_poly, grid_map)

        return [best_poly]

    def filter_using_grid_map(self, best_poly, grid_map):

        interp_polyline = interp_poly_r(best_poly, grid_map.grid_size)
        poly_grids = grid_map.grid_type.world2grid_batch(
            interp_polyline, grid_map.grid_size
        )
        valid_places = [grid in grid_map.grid_map for grid in poly_grids]
        interp_polyline = interp_polyline[valid_places]
        if len(interp_polyline) < 2:
            return None
        interp_polyline = interp_polyline[rdp_simpl(interp_polyline, 0.01)]

        return interp_polyline

    def select_best_polyline(self, poly_candidates, observations, grid_map=None):
        # use grid map to select the best polyline
        if grid_map is None:
            grid_map = GridMap(self.cfg.fitting.grid)
            grid_map.add_polylines(observations)
        if len(poly_candidates) > 1:
            metrics = [self.compute_score(poly, grid_map) for poly in poly_candidates]
            ious = [m["iou"] for m in metrics]
            best_idx = np.argmax(ious)
            best_poly = poly_candidates[best_idx]
        else:
            best_poly = poly_candidates[0]

        return best_poly, grid_map

    def compute_score(self, polyline: np.ndarray, grid_map: GridMap):
        metric = {}
        polyline_ls = LineString(polyline).buffer(0.5)
        all_grids_in_map = set(list(grid_map.grid_map.keys()))
        grid_map_area = len(all_grids_in_map) * grid_map.grid_size**2
        if (
            polyline_ls.area > grid_map_area * 10
            or polyline_ls.area < grid_map_area / 10
        ):
            metric = {
                "recall": 0,
                "iou": 0,
                "precision": 0,
            }
            return metric

        # polygon = np.array(polyline_ls.exterior.coords)
        # grid_map.visualize_polylines([polygon])

        grid_polyline = grid_map.grid_type.world2grid_batch(
            polyline, grid_map.grid_size
        )
        # Option 1: use the contour instead of the filled polygon
        # all_grids_in_polygon = find_pixels_in_polygon_contour(grid_polygon, thickness=3)

        # Option 2: pass the polygon contour to find_pixels_in_polylines
        # Note: convert the polygon to polylines format (list of arrays)
        # all_grids_in_polygon = find_pixels_in_polylines([grid_polygon])

        # Option 3: emulate a buffer with morphological dilation
        # Convert the 0.3 m buffer distance to pixels
        buffer_pixels = max(1, int(0.3 / grid_map.grid_size))
        all_grids_in_polygon = find_pixels_in_buffered_polyline(
            grid_polyline, buffer_pixels
        )
        # grid_map.visualize_points(
        #     grid_map.grid_type.grid2world_batch(
        #         all_grids_in_polygon, grid_map.grid_size
        #     )
        # )
        all_grids_in_polygon = set(
            [tuple(grid) for grid in all_grids_in_polygon.tolist()]
        )
        # self.visualize_grid_overlap(all_grids_in_polygon, all_grids_in_map)
        intersection = all_grids_in_polygon.intersection(all_grids_in_map)
        recall = len(intersection) / len(all_grids_in_map)
        iou = len(intersection) / len(all_grids_in_polygon.union(all_grids_in_map))
        metric["recall"] = recall
        metric["iou"] = iou

        grid_polyline = grid_map.grid_type.world2grid_batch(
            polyline, grid_map.grid_size
        )
        intersection = [grid for grid in grid_polyline if grid in all_grids_in_map]
        precision = len(intersection) / len(grid_polyline)

        metric["precision"] = precision
        return metric

    def get_initial_curve(self, observations, method="flow_map"):
        if method == "flow_map":
            flow_map = GridFlowMap(self.cfg.fitting.grid)
            curve = flow_map.find_the_best_path(observations)
            # flow_map = WaveFrontCurveFitter(self.cfg.fitting.grid)
            # curve_list = flow_map.fit(observations)
            # curve = curve_list[np.argmax([compute_length(x) for x in curve_list])]
            if len(curve) == 0:
                curve = observations[len(observations) // 2]
        elif method == "longest":
            curve = observations[np.argmax([compute_length(x) for x in observations])]
        elif method == "middle":
            curve = observations[len(observations) // 2]
        elif method in ["concave", "convex"]:
            points = voxel_downsample(
                np.concatenate(
                    [
                        interp_poly_r(obs, self.cfg.fitting.grid.size / 2)
                        for obs in observations
                    ],
                    axis=0,
                ),
                self.cfg.fitting.grid.size / 2,
            )
            if method == "concave":
                try:
                    curve = concave_hull_shapely(points)
                except Exception as e:
                    curve = []
            else:
                curve = convex_hull_shapely(points)
        else:
            raise ValueError("Invalid method: {}".format(method))

        if len(curve) < 2:
            # print("No initial curve found, using the longest observation")
            curve = observations[np.argmax([compute_length(x) for x in observations])]

        curve = self.simplify_polyline(curve, self.cfg.fitting.simplify.initial)

        return curve

    def simplify_polyline(self, curve, method):
        if "rdp" in method:
            thd = float(method.split("_")[-1])
            curve = curve[rdp_simpl(curve, thd)]
        elif "none" in method:
            pass
        else:
            raise ValueError("Invalid simplify method: {}".format(method))

        return curve

    def get_curve_approx(self):
        return RobustChebyshevApprox(self.cfg)

    def fit_polyline(self, observations, p_mode=None, initial_mtd=None, match_mtd=None):
        timer.tic("fit_polyline")
        if len(observations) == 0:
            return []

        p_mode = self.cfg.fitting.polyline.p_mode if p_mode is None else p_mode
        initial_mtd = (
            self.cfg.fitting.polyline.initial_mtd
            if initial_mtd is None
            else initial_mtd
        )
        match_mtd = (
            self.cfg.fitting.polyline.match_mtd if match_mtd is None else match_mtd
        )

        # Get the initial polyline by flow map
        if p_mode != "auto":
            initial_curve = self.get_initial_curve(observations, method=initial_mtd)
        else:
            initial_curve = None

        # self.visualize_fit_plt([initial_curve], observations, title="Initial Polylines")

        # Choose the fitter type from the config
        curve_approx = self.get_curve_approx()
        curve_candidates = curve_approx.robust_fit(
            observations,
            initial_curve=initial_curve,
            p_mode=p_mode,
            match_mtd=match_mtd,
        )

        timer.toc("fit_polyline")
        return curve_candidates

    def fit_polygon(self, observations, p_mode, match_mtd):
        timer.tic("fit_polygon")
        if len(observations) == 0:
            return []

        if self.cfg.fitting.polygon.initial_mtd == "hull":
            initial_polygons = [
                self.get_initial_curve(observations, method="concave"),
                self.get_initial_curve(observations, method="convex"),
            ]
        else:
            initial_polygons = [
                self.get_initial_curve(
                    observations, method=self.cfg.fitting.polygon.initial_mtd
                )
            ]
        initial_polygons = [poly for poly in initial_polygons if len(poly) > 2]
        # self.visualize_fit_plt(initial_polygons, observations, title="Initial Polygons")

        curve_list = []
        for initial_polygon in initial_polygons:
            # refine by chebyshev
            curve_approx = self.get_curve_approx()
            curves = curve_approx.robust_fit(
                observations,
                initial_curve=initial_polygon,
                p_mode=p_mode,
                match_mtd=match_mtd,
            )

            curve_list.extend(curves)
        timer.toc("fit_polygon")
        return curve_list
