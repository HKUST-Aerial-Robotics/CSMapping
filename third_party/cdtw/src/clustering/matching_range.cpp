// CSMapping, 2026-12-01: Extracted get_y_range unchanged from
// src/clustering/center_update.cpp at CDTW-Library fc1551a.
#include "clustering/center_update.h"

#include <algorithm>
#include <iterator>

namespace clustering {
    /**
     * \brief Get the range along the second curve matched to the point on the
     * first curve.
     * \param param_space_path The matching.
     * \param distance The distance along the first curve, indicating the point
     * of interest.
     * \return The range of distances along the second curve that correspond to
     * the range of points on the second curves all matched to the point at
     * `distance' on the first curve.
     */
    std::pair<distance_t, distance_t> get_y_range(
            Points const& param_space_path, distance_t distance) {
        std::vector<distance_t> x_coords;

        for (auto const& point: param_space_path)
            x_coords.emplace_back(point.x);

        if (distance > param_space_path.back().x)
            distance = param_space_path.back().x;

        auto it = std::lower_bound(x_coords.begin(), x_coords.end(), distance);
        auto index = static_cast<std::size_t>(
            std::distance(x_coords.begin(), it));

        if (x_coords[index] > distance && index > 0)
            index--;
        if (index == x_coords.size() - 1)
            return {param_space_path.back().y, param_space_path.back().y};

        auto line = Line::fromTwoPoints(param_space_path[index],
            param_space_path[index + 1]);

        if (!line.isVertical()) {
            distance_t num = line.getY(distance);
            if (approx_zero(num))
                num = 0.0;
            return {num, num};
        }

        auto next_index = index + 1;
        while (next_index < param_space_path.size() &&
                param_space_path[next_index].x == param_space_path[index].x)
            ++next_index;
        return {param_space_path[index].y, param_space_path[next_index - 1].y};
    }
}  // namespace clustering
