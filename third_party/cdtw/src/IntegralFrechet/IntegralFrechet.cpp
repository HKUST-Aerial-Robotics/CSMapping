#include "IntegralFrechet/IntegralFrechet.h"
#include "clustering/center_update.h"
#include "utils/a_star.h"
#include "IntegralFrechet/Cell.h"
#include "IntegralFrechet/metrics/include.h"

IntegralFrechet::IntegralFrechet(
    CurveCDTW const &c1,
    CurveCDTW const &c2,
    ParamMetric metric,
    distance_t res,
    MatchingBand const *const b) : curve1(c1),
                                   curve2(c2),
                                   resolution(res),
                                   band(b),
                                   param_metric(metric),
                                   fix_c1(true) {}

IntegralFrechet::IntegralFrechet(
    CurveCDTW const &c1,
    CurveCDTW const &c2,
    ParamMetric metric,
    distance_t res) : curve1(c1),
                      curve2(c2),
                      resolution(res),
                      band(nullptr),
                      param_metric(metric),
                      fix_c1(true) {}

IntegralFrechet::IntegralFrechet(CurveCDTW const &c1, CurveCDTW const &c2, distance_t res) : curve1(c1),
                                                                                             curve2(c2),
                                                                                             resolution(res),
                                                                                             band(nullptr),
                                                                                             param_metric(ParamMetric::L1),
                                                                                             fix_c1(true) {}

IntegralFrechet::IntegralFrechet(CurveCDTW const &c1, CurveCDTW const &c2, distance_t res, bool fix_c1) : curve1(c1),
                                                                                                          curve2(c2),
                                                                                                          resolution(res),
                                                                                                          band(nullptr),
                                                                                                          param_metric(ParamMetric::L1),
                                                                                                          fix_c1(fix_c1) {}

Cell IntegralFrechet::get_cell(CPosition const &s, CPosition const &t) const
{
    auto const s1 = curve1.interpolate_at(s[0]);
    auto const s2 = curve2.interpolate_at(s[1]);
    auto const t1 = curve1.interpolate_at(t[0]);
    auto const t2 = curve2.interpolate_at(t[1]);
    return {s1, s2, t1, t2};
}

IntegralFrechet::MatchingResult IntegralFrechet::compute_matching()
{
    Node start{CPoint(0, 0), CPoint(0, 0)};
    Node goal{CPoint(curve1.size() - 1, 0), CPoint(curve2.size() - 1, 0)};

    // Matching from nodes to nodes (on cell boundaries)
    auto const search_result = bidirectional_dijkstra_search(*this, start, goal);
    auto const &node_matching = search_result.path;

    // Actual polygonal matching with arc-length coordinates
    Points matching{{0, 0}};

    for (std::size_t i = 1; i < node_matching.size(); ++i)
    {
        auto const s = node_matching[i - 1];
        auto const t = node_matching[i];

        auto const cell = get_cell(s, t);
        auto cell_matching = compute_cell_matching(cell, cell.s, cell.t);

        PointCDTW const offset(
            curve1.curve_length(s[0]),
            curve2.curve_length(s[1]));

        for (std::size_t j = 1; j < cell_matching.size(); ++j)
            matching.push_back(offset + cell_matching[j]);
    }
    return {
        search_result.cost,
        matching,
        search_result.stat,
    };
}

distance_t IntegralFrechet::cost(Cell const &cell,
                                 PointCDTW const &s, PointCDTW const &t) const
{
    Points const cell_matching = compute_cell_matching(cell, s, t);
    return compute_cell_cost(cell, cell_matching);
}

extern template Points compute_matching<ParamMetric::L1>(Cell const &, PointCDTW const &, PointCDTW const &);

extern template Points compute_matching<ParamMetric::LInfinity_NoShortcuts>(Cell const &,
                                                                            PointCDTW const &, PointCDTW const &);

Points IntegralFrechet::compute_cell_matching(Cell const &cell,
                                              PointCDTW const &s, PointCDTW const &t) const
{
    switch (param_metric)
    {
    case ParamMetric::L1:
        return ::compute_matching<ParamMetric::L1>(cell, s, t);
    case ParamMetric::LInfinity_NoShortcuts:
        return ::compute_matching<ParamMetric::LInfinity_NoShortcuts>(
            cell, s, t);
    default:
        throw std::invalid_argument("Unsupported norm");
    }
}

extern template distance_t integrate_linear_dist<ParamMetric::L1>(Cell const &, PointCDTW const &s,
                                                                  PointCDTW const &t);

extern template distance_t integrate_linear_dist<ParamMetric::LInfinity_NoShortcuts>(
    Cell const &, PointCDTW const &s, PointCDTW const &t);

distance_t IntegralFrechet::compute_cell_cost(Cell const &cell,
                                              Points const &matching) const
{
    switch (param_metric)
    {
    case ParamMetric::L1:
        return ::compute_cost<ParamMetric::L1>(cell, matching);
    case ParamMetric::LInfinity_NoShortcuts:
        return ::compute_cost<ParamMetric::LInfinity_NoShortcuts>(
            cell, matching);
    default:
        throw std::invalid_argument("Unsupported norm");
    }
}

//
// Requirements for A* algorithm:
//
void IntegralFrechet::get_neighbors(Node const &node,
                                    std::vector<Node> &neighbors, std::vector<cost_t> &costs,
                                    BFDirection dir) const
{
    // p: point in the cell
    CPoint const p1 = node[0];
    CPoint const p2 = node[1];

    // s: corner of the cell smaller than p w.r.t. `dir` (i.e. s <=_dir p)
    CPoint const s1 = dir == BFDirection::Forward ? p1.floor() : p1.ceil();
    CPoint const s2 = dir == BFDirection::Forward ? p2.floor() : p2.ceil();

    // t: corner of the cell greater than p w.r.t. `dir` (i.e. p <=_dir t)
    CPoint const t1 = dir == BFDirection::Forward
                          ? (p1.getPoint() == curve1.size() - 1 ? p1 : p1.floor() + 1)
                          : (p1.ceil().getPoint() == 0 ? p1 : p1.ceil() - 1);
    CPoint const t2 = dir == BFDirection::Forward
                          ? (p2.getPoint() == curve2.size() - 1 ? p2 : p2.floor() + 1)
                          : (p2.ceil().getPoint() == 0 ? p2 : p2.ceil() - 1);

    //
    // COMPUTE NEIGHBORS
    //

    if (p1 == t1 && p2 == t2)
    {
        // Subcell has no width and no height (Degenerate case #1)
        // -> We are at the end of the parameter region, nowhere to go from here.
        return;
    }

    // To prevent floating point errors we need to have a full cell in the forwards direction
    // and compute sampling points along its boundary.
    Cell const full_cell = dir == BFDirection::Forward
                               ? get_cell({s1, s2}, {t1, t2})
                               : get_cell({t1, t2}, {s1, s2});

    // CPosition of bottom-left corner of full_cell
    CPoint const fs1 = dir == BFDirection::Forward ? s1 : t1;
    CPoint const fs2 = dir == BFDirection::Forward ? s2 : t2;

    if (p1 == t1 || p2 == t2)
    {
        // Subcell has no width OR no height (Degenerate case #2)
        // -> We are along the parameter region boundary, only one neighbor makes sense.
        if (band == nullptr || band->contains_point(t1, t2))
            neighbors.push_back({t1, t2});
    }
    else
    {
        // At this point we have s <=_{dir} p <_{dir} t

        // Number of nodes along horizontal/vertical boundaries
        size_t n_h = 2;
        if (!fix_c1)
        {
            n_h = static_cast<std::size_t>(std::ceil(full_cell.len1 / resolution)) + 1;
        }
        auto const n_v = static_cast<std::size_t>(
                             std::ceil(full_cell.len2 / resolution)) +
                         1;
        // std::cout << "len1: " << full_cell.len1 << ", len2: " << full_cell.len2 << ", n_h: " << n_h << ", n_v: " << n_v << std::endl;
        //  TODO: Add intersections of ell_h/ell_v/ell_m with cell boundaries
        //  (and of adjacent cells)
        //  Cell boundary lines
        //  Line const bound_h = Line::horizontal(dir == BFDirection::Forward
        //      ? full_cell.t : full_cell.s);
        //  Line const bound_v = Line::vertical(dir == BFDirection::Forward
        //      ? full_cell.t : full_cell.s);

        // If there another cell above/below this cell...
        if (dir == BFDirection::Forward ? (t2.getPoint() + 1 < curve2.size())
                                        : (t2.getPoint() >= 1))
        {
            // ...sample points along the top/bottom boundary of the cell:
            for (std::size_t i = 0; i < n_h; ++i)
            {
                CPoint const o1 = fs1 + (static_cast<distance_t>(i) / (n_h - 1.0));
                if (dir == BFDirection::Forward ? o1 < p1 : o1 > p1)
                    continue;
                if (band != nullptr && !band->contains_point(o1, t2))
                    continue;

                neighbors.push_back({o1, t2});
            }
        }

        // If there another cell left/right of this cell...
        if (dir == BFDirection::Forward ? (t1.getPoint() + 1 < curve1.size())
                                        : (t1.getPoint() >= 1))
        {
            // ...sample points along the left/right boundary of the cell:
            for (std::size_t i = 0; i < n_v; ++i)
            {
                CPoint const o2 = fs2 + (static_cast<distance_t>(i) / (n_v - 1.0));
                if (dir == BFDirection::Forward ? o2 < p2 : o2 > p2)
                    continue;
                if (band != nullptr && !band->contains_point(t1, o2))
                    continue;

                neighbors.push_back({t1, o2});
            }
        }

        // Always try to add top-right (or bottom-left) corner
        if (band == nullptr || band->contains_point(t1, t2))
            neighbors.push_back({t1, t2});
    }

    //
    // COMPUTE COSTS
    //
    PointCDTW const s = {
        curve1.curve_length(fs1, node[0]),
        curve2.curve_length(fs2, node[1]),
    };

    for (auto const &neighbor : neighbors)
    {
        PointCDTW const t = {
            curve1.curve_length(fs1, neighbor[0]),
            curve2.curve_length(fs2, neighbor[1]),
        };

        if (dir == BFDirection::Forward)
            costs.push_back(cost(full_cell, s, t));
        else
            costs.push_back(cost(full_cell, t, s));
    }
}

std::vector<std::vector<ContinuousDTW::MatchingResult>>
ContinuousDTW::get_matching_points(Points const &param_space_path, CurveCDTW const &c1, CurveCDTW const &c2)
{
    /*
     * \brief Get the matching points on the second curve for each point on the first curve.
     * \param param_space_path The matching path in the parameter space represented as a sequence of points. x is the distance along the first curve, y is the distance along the second curve.
     * \param c1 The first curve.
     * \param c2 The second curve.
     * \return A sequence of sequences of matching points on the second curve for each point on the first curve.
     */
    // std::cout << "print param_space_path:" << std::endl;
    // for (auto point: param_space_path){
    //     std::cout << point.x << " " << point.y << std::endl;
    // }
    std::vector<std::vector<MatchingResult>> matching(c1.size());
    for (std::size_t i = 0; i < c1.size(); ++i)
    {
        distance_t dist = c1.curve_length(i);
        //			Find the range [y, y] on curve matched to point i of the center curve; the two y may be equal
        auto y_range = clustering::get_y_range(param_space_path, dist);
        // std::cout << "i = " << i << ", dist = " << dist << ", y range: " << y_range.first << ", " << y_range.second << std::endl;
        // if (i == c1.size() - 1){
        //     std::cout << "i = " << i << ", y range: " << y_range.first << ", " << y_range.second << std::endl;
        // }
        //			If only one point matches, insert that point
        if (approx_equal(y_range.first, y_range.second))
            matching[i].emplace_back(c2.interpolate_info(
                c2.get_cpoint_after(y_range.first)));
        else
        {
            //				If multiple points match, insert number_of_samples points
            distance_t length = y_range.second - y_range.first;
            distance_t ratio_to_curve_length = length / c2.curve_length();
            auto number_of_samples = static_cast<std::size_t>(
                2 * c2.size() * ratio_to_curve_length);
            if (number_of_samples == 0)
                number_of_samples = 1;

            distance_t dist_along_curve_last = -1;
            const distance_t EPSILON = 0.1;
            for (std::size_t j = 0; j < number_of_samples + 1; ++j)
            {
                distance_t dist_along_curve = y_range.first + j * length / number_of_samples;
                if (approx_zero(dist_along_curve - dist_along_curve_last, EPSILON))
                    continue;
                //					Add the original curve points that lie in between
                if (j > 0)
                {
                    for (int id = 0; id < c2.size(); ++id)
                    {
                        if (c2.curve_length(id) > dist_along_curve_last + EPSILON &&
                            c2.curve_length(id) < dist_along_curve - EPSILON)
                        {
                            matching[i].emplace_back(std::make_pair(id, 0));
                        }
                    }
                }
                dist_along_curve_last = dist_along_curve;
                matching[i].emplace_back(c2.interpolate_info(
                    c2.get_cpoint_after(dist_along_curve)));
            }
        }
    }
    return matching;
}

std::pair<distance_t, Eigen::MatrixX2d> length_matching(Eigen::MatrixX2d const &points1,
                                                        Eigen::MatrixX2d const &points2, distance_t res)
{
    Points p1, p2;
    for (int i = 0; i < points1.rows(); i++)
    {
        p1.emplace_back(points1(i, 0), points1(i, 1));
    }
    for (int i = 0; i < points2.rows(); i++)
    {
        p2.emplace_back(points2(i, 0), points2(i, 1));
    }
    CurveCDTW c1(p1);
    CurveCDTW c2(p2);
    if (res < 0)
    {
        res = std::max(static_cast<distance_t>((c1.curve_length() + c2.curve_length()) / (c1.size() + c2.size()) / 5),
                       0.5);
    }
    bool fix_c1 = false;
    auto integral_frechet = IntegralFrechet(c1, c2, res, fix_c1);
    const IntegralFrechet::MatchingResult &matching_result = integral_frechet.compute_matching();

    // std::cout << "print param_space_path:" << std::endl;
    // for (auto point: matching_result.matching){
    //     std::cout << point.x << " " << point.y << std::endl;
    // }
    Eigen::MatrixX2d matching_range(c1.size(), 2);
    for (std::size_t i = 0; i < c1.size(); ++i)
    {
        distance_t dist = c1.curve_length(i);
        //			Find the range [y, y] on curve matched to point i of the center curve; the two y may be equal
        auto y_range = clustering::get_y_range(matching_result.matching, dist);
        matching_range(i, 0) = y_range.first;
        matching_range(i, 1) = y_range.second;
    }

    distance_t cost = matching_result.cost;
    return std::make_pair(cost, matching_range);
}