"""Continuous dynamic time warping for polygon parameterization.

Adapted from VectorMapMerge (80897e6).
"""

import numpy as np
from scipy.interpolate import interp1d


class LengthMatchCDTW:

    def __init__(self, anchor_curve, parameters=None, res=0.5):
        self.anchor_curve = anchor_curve
        self.anchor_lengths = self.culmulative_length(anchor_curve[:, :2])
        self.parameters = self.anchor_lengths if parameters is None else parameters
        self.res = res
        self.anchor_length = self.anchor_lengths[-1]
        self.interp_func_A = interp1d(
            self.anchor_lengths,
            self.anchor_curve[:, :2],
            axis=0,
            kind="linear",
            fill_value="extrapolate",
        )

    def culmulative_length(self, line: np.ndarray):
        return np.cumsum(
            [0]
            + [np.linalg.norm(line[i] - line[i + 1]) for i in range(line.shape[0] - 1)]
        )

    def compute_parameters(self, curve):
        import cdtw_python as pycdtw

        # result: Nx2, each row is a pair of matched start and end lengths
        result = pycdtw.length_matching(
            curve[:, :2], self.anchor_curve[:, :2], self.res
        )
        matching_stats = self.regularize_parameters(result[1], curve[:, :2], 1)
        # self.visualize_cdtw(
        #     curve, matching_stats[0], title="forward", original_matching=result[1]
        # )

        result_reverse = pycdtw.length_matching(
            curve[:, :2], self.anchor_curve[:, :2][::-1], self.res
        )
        matching_stats_reverse = self.regularize_parameters(
            result_reverse[1], curve[:, :2], -1
        )
        # self.visualize_cdtw(curve, np.mean(result_reverse[1], axis=1), "cdtw2")

        matching_lengths = (
            matching_stats[0]
            if matching_stats[2] < matching_stats_reverse[2]
            else matching_stats_reverse[0]
        )
        # matching_lengths_rev = (
        #     matching_stats_reverse[0]
        #     if matching_stats[1] < matching_stats_reverse[1]
        #     else matching_stats[0]
        # )

        # print("residual: ", min(residual, residual_reverse))
        if min(matching_stats[2], matching_stats_reverse[2]) > 3:
            # print(
            #     "length matching failed, ",
            #     min(matching_stats[2], matching_stats_reverse[2]),
            # )
            # self.visualize_cdtw(curve, matching_lengths, "Fail")
            return None
        # self.visualize_cdtw(curve, matching_lengths, "Success")
        # self.visualize_cdtw(curve, matching_lengths_rev, "Fail")

        parameters = self.length2parameters(matching_lengths, curve)
        # save_path = os.path.join(
        #     os.path.dirname(get_log_file_path()),
        #     "../robust_fit_individual/{}.png".format(perf_counter_ns()),
        # )
        # pu.plot_chains_and_parameters(
        #     [curve, self.anchor_curve],
        #     [parameters, self.parameters],
        #     save_path=save_path,
        # )

        return parameters

    def length2parameters(self, lengths, curve):
        interp_func = interp1d(
            self.anchor_lengths,
            self.parameters,
            kind="linear",
            fill_value="extrapolate",
        )
        min_length, max_length = 0, self.anchor_length
        # find lengths between min_length and max_length and return indexes
        valid_pos = (lengths >= min_length) & (lengths <= max_length)
        lower_index, upper_index = np.where(valid_pos)[0][[0, -1]]
        # only use the valid part
        lengths[lower_index : upper_index + 1] = interp_func(
            lengths[lower_index : upper_index + 1]
        )
        # for the invalid part, use the original curve to extrapolate
        forward = 1 if lengths[upper_index] > lengths[lower_index] else -1
        for i in reversed(range(lower_index)):
            lengths[i] = (
                lengths[i + 1] - np.linalg.norm(curve[i + 1] - curve[i]) * forward
            )
        for i in range(upper_index + 1, lengths.shape[0]):
            lengths[i] = (
                lengths[i - 1] + np.linalg.norm(curve[i] - curve[i - 1]) * forward
            )
        return lengths

    def regularize_parameters(self, matching_lengths, curve, direction=1):
        """
        matching_lengths: Nx2, each row is a pair of matched start and end lengths on the anchor curve
        curve: Nx2, the first two columns are the x and y coordinates
        N=N
        """

        # Find valid part
        # start part exceeds the anchor curve
        valid_pos_s = np.ones(matching_lengths.shape[0], dtype=bool)
        for i in range(matching_lengths.shape[0] - 1):
            valid_pos_s[i] = (
                abs(matching_lengths[i, 1] - matching_lengths[i + 1, 0]) > 1e-2
            )
            if valid_pos_s[i]:
                break
        # end part exceeds the anchor curve
        valid_pos_e = np.ones(matching_lengths.shape[0], dtype=bool)
        for i in reversed(range(1, matching_lengths.shape[0])):
            valid_pos_e[i] = (
                abs(matching_lengths[i, 1] - matching_lengths[i - 1, 0]) > 1e-2
            )
            if valid_pos_e[i]:
                break

        # the matching part should be continuous
        matching_lengths = np.mean(matching_lengths, axis=1)
        curve_interval = np.linalg.norm(np.diff(curve, axis=0), axis=1)
        match_interval = np.diff(matching_lengths, axis=0)
        valid_pos_c = np.abs(curve_interval - match_interval) < 2
        valid_pos_c = np.concatenate([valid_pos_c, [False]]) | np.concatenate(
            [[False], valid_pos_c]
        )
        # the distance between the curve and the matched points on the anchor curve
        matching_lengths_tmp = (
            matching_lengths
            if direction == 1
            else self.anchor_length - matching_lengths
        )
        valid_pos_d = (
            np.linalg.norm(
                curve[:, :2] - self.interp_func_A(matching_lengths_tmp), axis=1
            )
            < 3
        )

        valid_pos = valid_pos_s & valid_pos_e & valid_pos_c & valid_pos_d

        # Keep curves whose valid length and valid length ratio exceed the thresholds
        curve_lengths = self.culmulative_length(curve[:, :2])
        valid_length = overlap_length(curve, valid_pos)
        if valid_length < 2 and valid_length / curve_lengths[-1] < 0.5:
            # print("length matching failed, ", overlap_length(curve, valid_pos))
            return None, np.inf, np.inf

        interp_func = interp1d(
            curve_lengths[valid_pos],
            matching_lengths[valid_pos],
            kind="linear",
            fill_value="extrapolate",
        )
        valid_index = np.where(valid_pos)[0]
        lower_index, upper_index = valid_index[0], valid_index[-1]
        matching_lengths[lower_index : upper_index + 1] = interp_func(
            curve_lengths[lower_index : upper_index + 1]
        )

        # if the number of valid points is less than 2
        # Find the longest subsequence with valid mask being True
        # valid_subseq = find_longest_subseq(valid_pos.tolist())
        # if len(valid_subseq) < 2:
        #     return None, np.inf, np.inf
        # lower_index,upper_index = valid_subseq[0], valid_subseq[-1]

        for i in reversed(range(lower_index)):
            matching_lengths[i] = matching_lengths[i + 1] - np.linalg.norm(
                curve[i + 1] - curve[i]
            )
        for i in range(upper_index, matching_lengths.shape[0]):
            matching_lengths[i] = matching_lengths[i - 1] + np.linalg.norm(
                curve[i] - curve[i - 1]
            )

        if direction == -1:
            matching_lengths = self.anchor_length - matching_lengths

        # compute the residuals
        matched_curve = self.interp_func_A(matching_lengths)
        residuals = np.linalg.norm(matched_curve - curve[:, :2], axis=1)
        residual = np.mean(residuals)
        res_in_valid_part = np.mean(residuals[np.array(valid_pos)])

        return matching_lengths, residual, res_in_valid_part


def overlap_length(polyline, overlap_flag):
    """
    Compute the overlap length of a polyline given the overlap flag.

    :param polyline: The polyline as a numpy array.
    :param overlap_flag: The overlap flag as a boolean array.
    :return: The overlap length.
    """
    if not np.any(overlap_flag):
        return 0

    # Identify continuous overlapping segments
    continue_overlap = []
    current_segment = []

    for i, is_overlapping in enumerate(overlap_flag):
        if is_overlapping:
            current_segment.append(i)
        elif current_segment:
            continue_overlap.append(current_segment)
            current_segment = []

    if current_segment:
        continue_overlap.append(current_segment)

    # Calculate overlap lengths
    op_len = 0
    for segment in continue_overlap:
        if len(segment) >= 2:
            for i in range(len(segment) - 1):
                op_len += np.linalg.norm(
                    polyline[segment[i]] - polyline[segment[i + 1]]
                )

    return op_len
