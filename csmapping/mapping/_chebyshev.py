"""Chebyshev curve fitting and point parameterization.

Adapted from VectorMapMerge (80897e6).
"""

from typing import List

import numpy as np
import open3d as o3d
from concave_hull import convex_hull
from numpy.polynomial import Chebyshev

from ._cdtw import LengthMatchCDTW
from ._geometry import culmulative_length, downsample_points, interp_poly_param_with_r, interp_poly_r, rdp_simpl
from ._robust import gnc_regression_torch2
from ._runtime import get_logger, mt_wrapper, timer, writer


class RobustChebyPointsApprox:

    def __init__(self, cfg):
        self.cfg = cfg
        self.cheb_nn_radius = cfg.fitting.cheb_nn_radius
        self.rsp_res = cfg.fitting.rsp_res
        self.polygon_close_thd = 0.5
        self.coeffs = None
        self.logger = get_logger()

    def cheby_fit_wrapper2(self, sample_points, sample_ts):

        timer.tic("decide degrees candidates")
        sample_ts = self.t_normalize(sample_ts)
        cond_num_dict = {}
        T_matrix_dict = {}

        def get_T_matrix(degree):
            if degree not in T_matrix_dict:
                T_matrix = np.array(
                    [Chebyshev.basis(i)(sample_ts) for i in range(degree + 1)]
                ).T
                T_matrix_dict[degree] = T_matrix
            return T_matrix_dict[degree]

        def get_condition_number(degree):
            if degree not in cond_num_dict:
                T_matrix = get_T_matrix(degree)
                cond_num_dict[degree] = np.linalg.cond(T_matrix)
                # cond_num_dict[degree] = torch.linalg.cond(torch.tensor(T_matrix).cuda())
            return cond_num_dict[degree]

        def binary_search_degree(low, high, condition_num_thd):
            MAX_DEGREE = 400
            while get_condition_number(high) < condition_num_thd and high < MAX_DEGREE:
                high = min(high * 2, MAX_DEGREE)
            while low < high:
                mid = (low + high) // 2
                cond_num = get_condition_number(mid)
                if cond_num > condition_num_thd:
                    high = mid - 1
                else:
                    low = mid + 1
            return max(low, high)

        # Find max_degree using binary search
        total_length = np.max(sample_ts) - np.min(sample_ts)
        initial_max_degree = min(
            max(int(total_length / 3), 50), sample_points.shape[0] - 1
        )
        max_degree = binary_search_degree(
            2, initial_max_degree, self.cfg.fitting.max_cond_num
        )

        # Find min_degree using binary search starting from max_degree
        min_degree = binary_search_degree(2, max_degree, self.cfg.fitting.min_cond_num)
        timer.toc("decide degrees candidates")

        # self.logger.info(
        #     "Max degree: {}/{} Min degree: {}/{}".format(
        #         max_degree,
        #         get_condition_number(max_degree),
        #         min_degree,
        #         get_condition_number(min_degree),
        #     )
        # )

        timer.tic("solve_ax_b multiple candidates")
        coeffs_candidates = []
        # Includes the start and end points
        degrees_candidates = sorted(
            list(
                set(
                    np.linspace(
                        min_degree, max_degree, self.cfg.fitting.cand_num, dtype=int
                    ).tolist()
                )
            )
        )
        degrees_candidates = [
            candidate
            for candidate in degrees_candidates
            if get_condition_number(candidate) < self.cfg.fitting.max_cond_num
        ]
        if len(degrees_candidates) == 0:
            return None
        for degree in degrees_candidates:
            coeffs = self.chebyshev_fit(sample_points, sample_ts, degree)
            coeffs_candidates.append(coeffs)
        timer.toc("solve_ax_b multiple candidates")

        return coeffs_candidates

    def chebyshev_fit(
        self,
        sample_points: np.ndarray,
        sample_ts: np.ndarray,
        degree: float,
        return_inliers=False,
    ):
        """
        Fit a 3D curve using Chebyshev polynomials.

        :params sample_points: Nx3 array-like of sample sample_points (x, y, z).
        :params sample_ts: Nx1 array-like of parameter values.
        :params degree: The degree of the Chebyshev polynomial to fit.
        :return: Coefficients of the Chebyshev polynomial for each dimension. dim x degree+1
        """
        # Fit each dimension
        inliers = np.ones(sample_points.shape[0], dtype=bool)
        # Generate the Vandermonde matrix for Chebyshev polynomials
        T_matrix = np.array(
            [Chebyshev.basis(i)(sample_ts) for i in range(degree + 1)]
        ).T

        # coeffs, weights = solve_ax_b(
        #     T_matrix,
        #     sample_points,
        #     method=self.cfg.fitting.axb_solver,
        #     noise_bound=self.cheb_nn_radius,
        # )
        # inliers = inliers & (weights > 0.5)

        coeffs = []
        for d in range(sample_points.shape[1]):
            coeffs_, weights = gnc_regression_torch2(
                T_matrix,
                sample_points[:, d : d + 1],
                noise_bound=self.cfg.fitting.noise_bound,
            )
            coeffs.append(coeffs_)
            inliers = inliers & (weights > 0.5)
        coeffs = np.concatenate(coeffs, axis=0)

        if return_inliers:
            return coeffs, inliers
        else:
            return coeffs

    def sample_curve(self, coeffs, t):

        points = []
        for i, coeff in enumerate(coeffs):
            cheb_i = np.polynomial.chebyshev.chebval(t, coeff)
            points.append(cheb_i)
        points = np.array(points).T

        return points

    def t_normalize(self, t, t_min=None, t_max=None):
        t = np.array(t)
        if t_min is None and t_max is None:
            t_min, t_max = np.min(t), np.max(t)
        t = (2 * t - t_min - t_max) / (t_max - t_min + 1e-6)
        t = np.clip(t, -1, 1)
        return t

    def sample_n_points(self, coeffs, sample_num):
        t = np.linspace(-1, 1, sample_num, endpoint=True)
        return self.sample_curve(coeffs, t)

    def downsample_samples_by_fixed_num(self, sample_points, t, max_num=15000):
        # downsample sample points and t to reduce computation
        if sample_points.shape[0] <= max_num:
            return sample_points, t

        max_num = min(max_num, sample_points.shape[0])
        voxel_size = self.rsp_res
        num_in_voxel = 3

        while True:
            sample_points_new, t_new = self.downsample_samples_robust(
                sample_points, t, voxel_size, num_in_voxel=num_in_voxel
            )
            if sample_points_new.shape[0] <= max_num:
                break
            num_in_voxel -= 1
            if num_in_voxel < 1:
                voxel_size *= 1.5
                num_in_voxel = 3

        # ds_indices = np.random.choice(sample_points.shape[0], max_num, replace=False)
        # sample_points = sample_points[ds_indices]
        # t = t[ds_indices]
        return sample_points_new, t_new

    def downsample_samples_robust(
        self, sample_points, sampled_ts, voxel_size, num_in_voxel=1
    ):
        # downsample sample points and t to reduce computation using voxelization
        pcd = o3d.geometry.PointCloud()
        dim = sample_points.shape[1]
        if dim == 2:
            sample_points = np.concatenate(
                [sample_points, np.zeros((sample_points.shape[0], 1))], axis=1
            )
        pcd.points = o3d.utility.Vector3dVector(sample_points)
        min_bound = pcd.get_min_bound()
        max_bound = pcd.get_max_bound()
        ds_pcd, _, index = pcd.voxel_down_sample_and_trace(
            voxel_size, min_bound, max_bound
        )

        centers = np.array(ds_pcd.points)[:, :dim]
        ds_points, ds_t = [], []
        for idx, point in zip(index, centers):
            t_candidates = sampled_ts[idx]
            if len(t_candidates) == 0:
                continue
            num_to_select = min(num_in_voxel, len(t_candidates))
            if num_to_select == 1:
                t = np.median(t_candidates)
                ds_points.append(point)
                ds_t.append(t)
            else:
                t_candidates = sorted(t_candidates)
                t = t_candidates[
                    len(t_candidates) // 2
                    - num_to_select // 2 : len(t_candidates) // 2
                    + num_to_select // 2
                    + 1
                ]
                ds_points.extend([point] * len(t))
                ds_t.extend(t)

        ds_points = np.array(ds_points)
        ds_t = np.array(ds_t)

        return ds_points, ds_t


class RobustChebyshevApprox(RobustChebyPointsApprox):
    """Approximate a curve using Chebyshev polynomials."""

    def __init__(self, cfg):
        super().__init__(cfg)
        self.cdtw_res = cfg.fitting.cdtw.resolution

    def intra_association(
        self,
        polylines: List[np.ndarray],
        initial_curve=None,
        p_mode="auto",
        match_mtd="knn",
    ):

        if p_mode == "ref" and match_mtd == "knn":
            # Faster with this, but slightly less accurate
            return self.intra_association_based_knn(polylines, initial_curve)

        if p_mode == "ref":
            timer.tic("parameterize_polylines_by_ref")
            ts = self.parameterize_polylines_by_ref(
                polylines, initial_curve, match_mtd=match_mtd
            )
            timer.toc("parameterize_polylines_by_ref")
        elif p_mode == "polygon":
            timer.tic("parameterize_polylons")
            ts, polylines = self.parameterize_polygons(
                polylines, initial_curve, match_mtd=match_mtd
            )
            timer.toc("parameterize_polylons")
        else:
            raise ValueError("Invalid parameterization mode: {}".format(p_mode))

        # save_path = os.path.join(
        #     os.path.dirname(get_log_file_path()),
        #     "../robust_fit/{}.png".format(perf_counter_ns()),
        # )
        # pu.plot_chains_and_parameters(polylines, ts, save_path=None)

        sample_points, sample_t, new_polylines, new_ts = self.adaptive_resample(
            polylines, ts
        )
        # self.logger.debug(f"Sampled points: {sample_points.shape}, t: {t.shape}")

        return sample_points, sample_t

    def robust_fit(
        self,
        polylines: List[np.ndarray],
        initial_curve=None,
        p_mode="ref",
        match_mtd="knn",
    ) -> np.ndarray:
        # this function only accepts polylines as input instead of unordered points
        # p_mode: parameterization mode

        timer.tic("robust_fit")

        sample_points, t = self.intra_association(
            polylines, initial_curve, p_mode, match_mtd
        )

        if len(sample_points) == 0:
            return [initial_curve.copy()]

        writer.write("sample_points", len(sample_points))

        # self.coeffs = self.cheby_fit_wrapper(sample_points, t, new_polylines, new_ts)
        coeffs_candidates = self.cheby_fit_wrapper2(sample_points, t)
        if coeffs_candidates is None:
            return [initial_curve.copy()]
        # coeffs_candidates = self.cheby_fit_wrapper3(sample_points, t)

        length = t.max() - t.min()
        sample_num = max(20, int(length / 0.5) + 1)

        curve_candidates = []
        for coeffs in coeffs_candidates:
            best_curve = self.sample_n_points(coeffs, sample_num)
            best_curve = best_curve[rdp_simpl(best_curve, self.cfg.polyline.rdp_eps)]
            curve_candidates.append(best_curve)

        timer.toc("robust_fit")

        return curve_candidates

    def adaptive_resample(self, polylines, ts, min_num=20):
        rsp_res = self.rsp_res
        resampled_num = 0
        while resampled_num < min_num:
            new_ts = []
            new_polylines = []
            for t_c, polyline in zip(ts, polylines):
                if t_c is None:
                    continue
                new_polyline, new_t = interp_poly_param_with_r(polyline, t_c, rsp_res)
                new_ts.append(new_t)
                new_polylines.append(new_polyline)

            if len(new_polylines) == 0:
                return [], [], [], []

            # pu.plot_chains_and_parameters(new_polylines, new_ts)

            sample_points = np.concatenate(new_polylines, axis=0)
            t = np.concatenate(new_ts, axis=0)
            if "voxel" in self.cfg.fitting.ds_mtd:
                num_in_voxel = int(self.cfg.fitting.ds_mtd.split("_")[-1])
                sample_points, t = self.downsample_samples_robust(
                    sample_points, t, rsp_res, num_in_voxel
                )
            elif "max_num" in self.cfg.fitting.ds_mtd:
                max_num = int(self.cfg.fitting.ds_mtd.split("_")[-1])
                sample_points, t = self.downsample_samples_by_fixed_num(
                    sample_points, t, max_num=max_num
                )
            else:
                raise ValueError(
                    "Invalid downsampling method: {}".format(self.cfg.fitting.ds_mtd)
                )
            resampled_num = sample_points.shape[0]
            rsp_res = rsp_res * 0.8
        return sample_points, t, new_polylines, new_ts

    def intra_association_based_knn(
        self, polylines: List[np.ndarray], initial_curve=None
    ):
        mini_num = 20
        rsp_res = self.rsp_res

        points = []
        while len(points) < mini_num:
            points = np.concatenate(
                [interp_poly_r(polyline, rsp_res) for polyline in polylines]
            )
            points = downsample_points(points, rsp_res)
            if len(points) < mini_num:
                rsp_res /= 2

        # parameterize points
        ref_param = culmulative_length(initial_curve)
        poly_nn = PolyCurveNN(initial_curve, rsp_res)
        n = points.shape[0]
        ts = np.ones(n) * np.nan
        for i in range(n):
            dpl, length = poly_nn.query(points[i])
            ts[i] = length + ref_param[0]

        return points, ts

    def parameterize_polygons(
        self, polylines: List[np.ndarray], initial_hull=None, match_mtd="cdtw"
    ):
        """
        Parameterize polylines using the naive method.
        """

        # 1. find the convex hull of all polylines and simplify it and parameterize it.
        n = len(polylines)
        if initial_hull is None:
            initial_hull = convex_hull(np.concatenate(polylines, axis=0))
            initial_hull = initial_hull[rdp_simpl(initial_hull, 0.2)]
        t_hull = culmulative_length(initial_hull)

        # for i in range(n):
        #     plt.plot(polylines[i][:, 0], polylines[i][:, 1], "g-")
        # plt.plot(initial_hull[:, 0], initial_hull[:, 1], "r-")
        # plt.show()

        # 2. for each polyline, find the nearest point on the initial_hull and break the polyline into two parts and simplify them.
        for i in range(n):
            hull_pt = initial_hull[0]
            # use hull_pt to break the polyline into two parts
            pt_dist = np.linalg.norm(polylines[i][:, :2] - hull_pt, axis=1)
            nearest_idx = np.argmin(pt_dist)
            if nearest_idx > 0:
                polylines.append(polylines[i][: nearest_idx + 1])
            if nearest_idx < polylines[i].shape[0] - 1:
                polylines.append(polylines[i][nearest_idx:])
        polylines = polylines[n:]
        # polylines = [polyline[rdp_simpl(polyline, 0.1)] for polyline in polylines]

        # 3. parameterize the simplified polylines
        n = len(polylines)
        ts = [None for _ in range(n)]
        tasks = [(polylines[i], initial_hull, t_hull, match_mtd) for i in range(n)]
        # tasks = tasks * 10
        # print("tasks: ", len(tasks))
        ts = mt_wrapper(
            self.parameterize_polyline, tasks, parallel_mtd="process", remove_none=False
        )
        # print("ts: ", len(ts))
        # for i in range(n):
        #     pu.plot_chains_and_parameters([initial_hull, polylines[i]], [t_hull, ts[i]])

        # 4. return the parameters and the broken polylines
        if len([t for t in ts if t is not None]) == 0:
            return [t_hull], [initial_hull]
        return ts, polylines

    def parameterize_polylines_by_ref(
        self, polylines: List[np.ndarray], ref_curve: np.ndarray, match_mtd="cdtw"
    ):
        """
        When the reference curve is given, parameterize polylines based on the reference curve.
        """
        if len(polylines) <= 1:
            return [culmulative_length(polylines[0])]
        n = len(polylines)
        ref_t = culmulative_length(ref_curve)

        ts = [None for _ in range(n)]
        # for i in range(n):
        #     ts[i] = self.parameterize_polyline(
        #         polylines[i], ref_curve, ref_t, match_mtd
        #     )
        args = [(polylines[i], ref_curve, ref_t, match_mtd) for i in range(n)]
        ts = mt_wrapper(
            self.parameterize_polyline, args, parallel_mtd="process", remove_none=False
        )
        return ts

    def parameterize_polyline(self, polyline, ref, ref_t, match_mtd):
        if match_mtd == "cdtw":
            matcher = LengthMatchCDTW(ref, ref_t, self.cdtw_res)
            t_c = matcher.compute_parameters(polyline)
        elif match_mtd == "knn":
            t_c = nearest_based_parameterize(ref, polyline, ref_t, self.rsp_res)
        else:
            raise ValueError("Invalid matching method: {}".format(match_mtd))
        return t_c


class PolyCurveNN:

    def __init__(self, polyline, rsp_res: float):
        self.rsp_res = rsp_res
        self.polyline = polyline

        self.lengths = np.linalg.norm(self.polyline[1:] - self.polyline[:-1], axis=1)
        self.cusum_length = np.concatenate(([0], np.cumsum(self.lengths)))

        self.resampled_polyline, self.resampled_index = interp_poly_r(
            polyline, self.rsp_res, return_index=True
        )

        # Use Open3D's KDTreeFlann instead of scipy's KDTree
        self.pcd = o3d.geometry.PointCloud()
        self.pcd.points = o3d.utility.Vector3dVector(
            np.pad(
                self.resampled_polyline,
                ((0, 0), (0, 3 - self.resampled_polyline.shape[1])),
            )
            if self.resampled_polyline.shape[1] < 3
            else self.resampled_polyline
        )
        self.kdtree = o3d.geometry.KDTreeFlann(self.pcd)

    def query(self, point):
        # Make sure point has 3 dimensions for Open3D KDTree
        if len(point) < 3:
            point_3d = np.pad(point, (0, 3 - len(point)))
        else:
            point_3d = point

        # Query the KDTree: returns [num_neighbors, indices, squared_distances]
        _, idx_list, dist_list = self.kdtree.search_knn_vector_3d(point_3d, 1)
        index = idx_list[0]

        # Get segment ID from resampled index
        seg_id = self.resampled_index[index]

        # Ensure we don't go out of bounds
        if seg_id >= len(self.polyline) - 1:
            seg_id = len(self.polyline) - 2

        segment = self.polyline[seg_id : seg_id + 2]

        line_vec = segment[1] - segment[0]
        pnt_vec = point[: len(segment[0])] - segment[0]  # Ensure same dimensions
        u = np.dot(pnt_vec, line_vec) / (
            np.dot(line_vec, line_vec) + 1e-10
        )  # Avoid division by zero
        u = max(0, min(1, u))
        nearest = segment[0] + u * line_vec
        dpl = np.linalg.norm(point[: len(nearest)] - nearest)  # Ensure same dimensions
        length = self.cusum_length[seg_id] + u * self.lengths[seg_id]

        return dpl, length


def nearest_based_parameterize(ref_curve, polyline, ref_t, rsp_res):
    poly_nn = PolyCurveNN(ref_curve, rsp_res)
    n = polyline.shape[0]
    ts = np.ones(n) * np.nan

    # Batch query instead of per-point queries
    _, lengths = poly_nn.query_batch(polyline)
    ts = lengths + ref_t[0]

    return ts
