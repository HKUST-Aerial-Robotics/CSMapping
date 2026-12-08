// CSMapping, 2026-12-01: Include the standard smart-pointer header directly.
#ifndef INTEGRAL_FRECHET_H
#define INTEGRAL_FRECHET_H

#include <iostream>
#include <memory>
#include <utility>
#include "IntegralFrechet/metrics.h"
#include "geom.h"
#include "CurveCDTW.h"
#include "IntegralFrechet/Cell.h"
#include "utils/a_star.h"
#include "IntegralFrechet/MatchingBand.h"
#include <Eigen/Core>

class IntegralFrechet
{
private:
    CurveCDTW const &curve1;
    CurveCDTW const &curve2;
    distance_t const resolution;
    MatchingBand const *const band;
    ParamMetric const param_metric;
    bool fix_c1 = true;

    Cell get_cell(CPosition const &s, CPosition const &t) const;

    Points compute_cell_matching(Cell const &cell,
                                 PointCDTW const &s, PointCDTW const &t) const;

    distance_t compute_cell_cost(Cell const &cell,
                                 Points const &matching) const;

    /**
     * Compute the cost of the optimal matching from the bottom-left corner to
     * the top-right corner of the cell.
     */
    distance_t cost(Cell const &cell, PointCDTW const &s, PointCDTW const &t) const;

public:
    IntegralFrechet(CurveCDTW const &c1, CurveCDTW const &c2, ParamMetric metric,
                    distance_t res, MatchingBand const *b);

    IntegralFrechet(CurveCDTW const &c1, CurveCDTW const &c2, ParamMetric metric,
                    distance_t res);

    IntegralFrechet(CurveCDTW const &c1, CurveCDTW const &c2, distance_t res);

    IntegralFrechet(CurveCDTW const &c1, CurveCDTW const &c2, distance_t res, bool fix_c1);

    struct MatchingResult
    {
        distance_t cost;
        Points matching;
        SearchStat search_stat;
    };

    MatchingResult compute_matching();

    //
    // Requirements for A* algorithm:
    //

    using cost_t = distance_t;
    using Node = CPosition;

    void get_neighbors(Node const &node, std::vector<Node> &neighbors,
                       std::vector<cost_t> &costs, BFDirection dir) const;

    PointCDTW node_as_point(Node const &node) const
    {
        return {
            curve1.curve_length(node[0]),
            curve2.curve_length(node[1])};
    }
};

class ContinuousDTW
{
    //	Continuous Dynamic Time Warping
public:
    using MatchingResult = std::pair<size_t, double>;

    std::shared_ptr<IntegralFrechet> integralFrechet;
    Points p1, p2;
    std::vector<distance_t> z1, z2;
    std::shared_ptr<CurveCDTW> curve1, curve2;
    distance_t res;
    std::vector<std::vector<MatchingResult>> matching_info_;

    ContinuousDTW(Eigen::MatrixX3d const &c1, Eigen::MatrixX3d const &c2, distance_t resolution)
    {
        p1.clear();
        p2.clear();
        for (int i = 0; i < c1.rows(); ++i)
        {
            p1.push_back(PointCDTW(c1(i, 0), c1(i, 1)));
            z1.push_back(c1(i, 2));
        }
        for (int i = 0; i < c2.rows(); ++i)
        {
            p2.push_back(PointCDTW(c2(i, 0), c2(i, 1)));
            z2.push_back(c2(i, 2));
        }
        res = resolution;
    }

    std::vector<Eigen::MatrixX3d> compute_matching()
    {
        curve1 = std::make_shared<CurveCDTW>(p1);
        curve2 = std::make_shared<CurveCDTW>(p2);
        integralFrechet = std::make_shared<IntegralFrechet>(*curve1, *curve2, ParamMetric::L1, res);

        IntegralFrechet::MatchingResult result = integralFrechet->compute_matching();
        Points &matching = result.matching;
        std::vector<std::vector<MatchingResult>> matching_points = get_matching_points(matching, *curve1, *curve2);

        std::vector<Eigen::MatrixX3d> matching_pts_3d(matching_points.size());
        std::vector<std::vector<MatchingResult>> matching_info(matching_points.size());
        matching_info_.resize(p1.size(), std::vector<MatchingResult>());
        for (size_t i = 0; i < matching_points.size(); ++i)
        {
            std::vector<Eigen::Vector3d> matching_pts_3d_i;
            std::vector<MatchingResult> matching_info_i;
            for (size_t j = 0; j < matching_points[i].size(); ++j)
            {
                auto [idx, fraction] = matching_points[i][j];
                if (approx_zero(fraction))
                {
                    matching_pts_3d_i.push_back(Eigen::Vector3d(p2[idx].x, p2[idx].y, z2[idx]));
                    matching_info_i.push_back(std::make_pair(idx, fraction));
                }
                else
                {
                    matching_pts_3d_i.push_back(Eigen::Vector3d(p2[idx].x * (1 - fraction) + p2[idx + 1].x * fraction,
                                                                p2[idx].y * (1 - fraction) + p2[idx + 1].y * fraction,
                                                                z2[idx] * (1 - fraction) + z2[idx + 1] * fraction));
                    matching_info_i.push_back(std::make_pair(idx, fraction));
                }
            }
            matching_pts_3d[i] = Eigen::MatrixX3d(matching_pts_3d_i.size(), 3);
            for (size_t j = 0; j < matching_pts_3d_i.size(); ++j)
            {
                matching_pts_3d[i].row(j) = matching_pts_3d_i[j];
            }
            matching_info_[i] = matching_info_i;
        }
        return matching_pts_3d;
    }

    std::vector<std::vector<MatchingResult>>
    get_matching_points(Points const &param_space_path, CurveCDTW const &c1, CurveCDTW const &c2);

    std::vector<std::vector<MatchingResult>> get_matching_info()
    {
        return matching_info_;
    }
};

class ContinuousDTW2 : public ContinuousDTW
{
    //	Continuous Dynamic Time Warping ++
public:
    Points new_p1, new_p2;
    std::vector<distance_t> new_z1, new_z2;
    std::pair<size_t, size_t> cut_idx;
    size_t endInNewp2;
    int cut_type = 0;

    ContinuousDTW2(Eigen::MatrixX3d const &c1, Eigen::MatrixX3d const &c2, distance_t resolution) : ContinuousDTW(c1, c2, resolution) {}

    void recut_polygon()
    {
        //		Find the closest distance between the point on the curve and the segments of the other curve
        distance_t min_dist = std::numeric_limits<distance_t>::max();
        PointCDTW closest_point;
        for (size_t i = 0; i < p1.size(); ++i)
        {
            for (size_t j = 0; j < p2.size() - 1; ++j)
            {
                auto [dist, point] = segPointMatch(p2[j], p2[j + 1], p1[i]);
                if (dist < min_dist)
                {
                    min_dist = dist;
                    closest_point = point;
                    cut_idx = std::make_pair(i, j);
                }
            }
        }

        //		new_p1.size() = p1.size() + 1, p1[cut_idx.first] is duplicated
        new_p1.insert(new_p1.end(), p1.begin() + cut_idx.first, p1.end());
        new_p1.insert(new_p1.end(), p1.begin(), p1.begin() + cut_idx.first + 1);
        new_z1.insert(new_z1.end(), z1.begin() + cut_idx.first, z1.end());
        new_z1.insert(new_z1.end(), z1.begin(), z1.begin() + cut_idx.first + 1);

        Points p2_copy = p2;
        std::vector<distance_t> z2_copy = z2;
        if (closest_point == p2[cut_idx.second])
        {
            cut_type = 0;
        }
        else if (closest_point == p2[cut_idx.second + 1])
        {
            ++cut_idx.second;
            cut_type = 1;
        }
        else
        {
            p2_copy.insert(p2_copy.begin() + cut_idx.second + 1, closest_point);
            z2_copy.insert(z2_copy.begin() + cut_idx.second + 1, z2_copy[cut_idx.second]);
            ++cut_idx.second;
            cut_type = 2;
        }

        //		new_p2.size() = p2.size() + 1 or 2, p2[cut_idx.second] is duplicated
        new_p2.insert(new_p2.end(), p2_copy.begin() + cut_idx.second, p2_copy.end());
        endInNewp2 = new_p2.size() - 1; // the index of the last point of the p2 in new_p2
        new_p2.insert(new_p2.end(), p2_copy.begin(), p2_copy.begin() + cut_idx.second + 1);
        new_z2.insert(new_z2.end(), z2_copy.begin() + cut_idx.second, z2_copy.end());
        new_z2.insert(new_z2.end(), z2_copy.begin(), z2_copy.begin() + cut_idx.second + 1);

        //		std::cout << "cut_idx: " << cut_idx.first << " " << cut_idx.second << ", origin_end: " << (origin_end + cut_idx.second) % p2.size() << std::endl;

        curve1 = std::make_shared<CurveCDTW>(new_p1);
        curve2 = std::make_shared<CurveCDTW>(new_p2);
    }

    MatchingResult recover_matching(const MatchingResult &result)
    {
        MatchingResult matching;
        if (cut_type == 0 || cut_type == 1)
        {
            matching.first = (result.first + cut_idx.second) % p2.size();
            matching.second = result.second;
        }
        else if (cut_type == 2)
        {
            if (result.first == 0 || result.first == new_p2.size() - 1)
            {
                matching.first = cut_idx.second - 1;
                distance_t fraction =
                    p2[cut_idx.second - 1].dist(new_p2[0]) / p2[cut_idx.second - 1].dist(p2[cut_idx.second]);
                if (result.first == new_p2.size() - 1)
                {
                    assert(matching.second == 0 && "matching.second != 0");
                    matching.second = fraction;
                }
                else
                {
                    matching.second = result.second * (1 - fraction) + fraction;
                }
            }
            else
            {
                matching.first = (result.first + cut_idx.second - 1) % p2.size();
                matching.second = result.second;
            }
        }
        return matching;
    }

    std::vector<Eigen::MatrixX3d> compute_matching()
    {

        recut_polygon();

        integralFrechet = std::make_shared<IntegralFrechet>(*curve1, *curve2, ParamMetric::L1, res);

        IntegralFrechet::MatchingResult result = integralFrechet->compute_matching();
        Points &matching = result.matching;
        std::vector<std::vector<MatchingResult>> matching_points = get_matching_points(matching, *curve1, *curve2);

        std::vector<Eigen::MatrixX3d> matching_pts_3d(matching_points.size());
        std::vector<std::vector<MatchingResult>> matching_info(matching_points.size());
        assert(matching_points.size() == (p1.size() + 1) && "N1 != p1.size() + 1");
        for (size_t i = 0; i < matching_points.size(); ++i)
        {
            std::vector<Eigen::Vector3d> matching_pts_3d_i;
            std::vector<MatchingResult> matching_info_i;
            for (size_t j = 0; j < matching_points[i].size(); ++j)
            {
                auto [idx, fraction] = matching_points[i][j];
                MatchingResult recovered_matching = recover_matching(matching_points[i][j]);
                if (approx_zero(fraction))
                {
                    //					if recovered_matching has been added to matching_info_i, then skip
                    if (std::find(matching_info_i.begin(), matching_info_i.end(), recovered_matching) !=
                        matching_info_i.end())
                    {
                        continue;
                    }
                    matching_pts_3d_i.push_back(Eigen::Vector3d(new_p2[idx].x, new_p2[idx].y, new_z2[idx]));
                    matching_info_i.push_back(recovered_matching);
                    //					std::cout << (i + cut_idx.first) % p1.size() << "-" << recovered_matching.first << " x: " << new_p2[idx].x << std::endl;
                }
                else
                {
                    //					if (idx == origin_end) {
                    //						std::cout << "skip: " << (i + cut_idx.first) % p1.size() << "-" << (idx + cut_idx.second) % p2.size()
                    //								  << " x: " << new_p2[idx].x << "*" << (1 - fraction) << " + " << new_p2[0].x << "*" << fraction << std::endl;
                    //						continue;
                    //					};
                    matching_pts_3d_i.push_back(
                        Eigen::Vector3d(new_p2[idx].x * (1 - fraction) + new_p2[idx + 1].x * fraction,
                                        new_p2[idx].y * (1 - fraction) + new_p2[idx + 1].y * fraction,
                                        new_z2[idx] * (1 - fraction) + new_z2[idx + 1] * fraction));
                    matching_info_i.push_back(recovered_matching);
                    //					std::cout << (i + cut_idx.first) % p1.size() << "-" << recovered_matching.first
                    //							  << " x: " << new_p2[idx].x << "*" << (1 - fraction) << " + " << new_p2[idx + 1].x << "*" << fraction << "=" << matching_pts_3d_i.back()[0] << std::endl;
                }
            }
            matching_pts_3d[i] = Eigen::MatrixX3d(matching_pts_3d_i.size(), 3);
            for (size_t j = 0; j < matching_pts_3d_i.size(); ++j)
            {
                matching_pts_3d[i].row(j) = matching_pts_3d_i[j];
            }
            matching_info[i] = matching_info_i;
        }

        //		Convert from polygon1 order to the original p1 order
        std::vector<Eigen::MatrixX3d> matching_pts_3d_(p1.size());
        matching_info_.resize(p1.size(), std::vector<MatchingResult>());
        for (size_t i = 0; i < matching_pts_3d.size(); ++i)
        {
            size_t origin_i = (i + cut_idx.first) % p1.size();
            if (i < matching_pts_3d.size() - 1)
            {
                matching_pts_3d_[origin_i] = matching_pts_3d[i];
                matching_info_[origin_i] = matching_info[i];
            }
            else
            {
                for (size_t j = 0; j < matching_pts_3d[i].rows(); ++j)
                {
                    if (std::find(matching_info_[origin_i].begin(), matching_info_[origin_i].end(),
                                  matching_info[i][j]) == matching_info_[origin_i].end())
                    {
                        matching_pts_3d_[origin_i].conservativeResize(matching_pts_3d_[origin_i].rows() + 1, 3);
                        matching_pts_3d_[origin_i].row(matching_pts_3d_[origin_i].rows() - 1) = matching_pts_3d[i].row(
                            j);
                        matching_info_[origin_i].push_back(matching_info[i][j]);
                    }
                }
            }
        }
        return matching_pts_3d_;
    }
};

class Boundary
{
public:
    size_t index;
    distance_t fraction;
    PointCDTW point;
    distance_t distance;

    Boundary(size_t index, distance_t fraction, PointCDTW point, distance_t distance) : index(index), fraction(fraction), point(point), distance(distance) {}

    Boundary()
    {
        index = 0;
        fraction = 0;
        point = PointCDTW();
        distance = std::numeric_limits<distance_t>::max();
    }
};

class PartialCDTW : public ContinuousDTW
{
    //	Partial Continuous Dynamic Time Warping
    std::pair<Boundary, Boundary> boundary1, boundary2;
    Points new_p1, new_p2;
    std::vector<distance_t> new_z1, new_z2;

public:
    PartialCDTW(Eigen::MatrixX3d const &c1, Eigen::MatrixX3d const &c2, distance_t resolution) : ContinuousDTW(c1, c2, resolution) {}

    void find_overlap_curve()
    {
        /*
         *------b1.first---------------b1.second
         *		b2.first---------------b2.second------
         * */
        Boundary b1_first = point2trajectory(p2.front(), p1);
        Boundary b1_second = point2trajectory(p2.back(), p1);
        Boundary b2_first = point2trajectory(p1.front(), p2);
        Boundary b2_second = point2trajectory(p1.back(), p2);
        if (b1_first.distance < b2_first.distance)
        {
            // keep the front of p2
            boundary1.first = b1_first;
            boundary2.first = Boundary(0, 0, p2.front(), b1_first.distance);
            //			std::cout << "b1_first: " << b1_first.index << " " << b1_first.fraction << " " << b1_first.point.x << " " << b1_first.point.y << " " << b1_first.distance << std::endl;
            //			std::cout << "p2.front(): " << p2.front().x << " " << p2.front().y << std::endl;
        }
        else
        {
            // keep the front of p1
            boundary1.first = Boundary(0, 0, p1.front(), b2_first.distance);
            boundary2.first = b2_first;
            //			std::cout << "b2_first: " << b2_first.index << " " << b2_first.fraction << " " << b2_first.point.x << " " << b2_first.point.y << " " << b2_first.distance << std::endl;
            //			std::cout << "p1.front(): " << p1.front().x << " " << p1.front().y << std::endl;
        }

        if (b2_second.distance < b1_second.distance)
        {
            // keep the back of p1
            boundary1.second = Boundary(p1.size() - 2, 1, p1.back(), b2_second.distance);
            boundary2.second = b2_second;
        }
        else
        {
            // keep the back of p2
            boundary1.second = b1_second;
            boundary2.second = Boundary(p2.size() - 2, 1, p2.back(), b1_second.distance);
        }
        ////		print boundary1, boundary2
        //		std::cout << "boundary1: " << boundary1.first.index << " " << boundary1.first.fraction << " " << boundary1.first.point.x << " " << boundary1.first.point.y << " " << boundary1.first.distance << std::endl;
        //		std::cout << "boundary1: " << boundary1.second.index << " " << boundary1.second.fraction << " " << boundary1.second.point.x << " " << boundary1.second.point.y << " " << boundary1.second.distance << std::endl;
        //		std::cout << "boundary2: " << boundary2.first.index << " " << boundary2.first.fraction << " " << boundary2.first.point.x << " " << boundary2.first.point.y << " " << boundary2.first.distance << std::endl;
        //		std::cout << "boundary2: " << boundary2.second.index << " " << boundary2.second.fraction << " " << boundary2.second.point.x << " " << boundary2.second.point.y << " " << boundary2.second.distance << std::endl;
        ////		print b1_first, b1_second, b2_first, b2_second
        //		std::cout << "b1_first: " << b1_first.index << " " << b1_first.fraction << " " << b1_first.point.x << " " << b1_first.point.y << " " << b1_first.distance << std::endl;
        //		std::cout << "b1_second: " << b1_second.index << " " << b1_second.fraction << " " << b1_second.point.x << " " << b1_second.point.y << " " << b1_second.distance << std::endl;
        //		std::cout << "b2_first: " << b2_first.index << " " << b2_first.fraction << " " << b2_first.point.x << " " << b2_first.point.y << " " << b2_first.distance << std::endl;
        //		std::cout << "b2_second: " << b2_second.index << " " << b2_second.fraction << " " << b2_second.point.x << " " << b2_second.point.y << " " << b2_second.distance << std::endl;

        for (size_t i = boundary1.first.index; i <= boundary1.second.index + 1; ++i)
        {
            new_p1.push_back(p1[i]);
            new_z1.push_back(z1[i]);
        }
        for (size_t i = boundary2.first.index; i <= boundary2.second.index + 1; ++i)
        {
            new_p2.push_back(p2[i]);
            new_z2.push_back(z2[i]);
        }

        curve1 = std::make_shared<CurveCDTW>(new_p1);
        curve2 = std::make_shared<CurveCDTW>(new_p2);

        //		print new_p1, new_p2
        //		std::cout << "size: " << new_p1.size() << " " << new_p2.size() << std::endl;
        //		for (size_t i = 0; i < new_p1.size(); ++i){
        //			std::cout << new_p1[i].x << " " << new_p1[i].y << std::endl;
        //		}
        //		std::cout << "-----------------" << std::endl;
        //		for (size_t i = 0; i < new_p2.size(); ++i){
        //			std::cout << new_p2[i].x << " " << new_p2[i].y << std::endl;
        //		}
    }

    Boundary point2trajectory(PointCDTW const &query, Points const &points)
    {
        // Find the closest distance between the point on the curve and the segments of the other curve
        // Return the index of the segment, the fraction of the distance along the segment, the closest point on the segment and the distance between the query point and the closest point
        Boundary result = Boundary(-1, 0, PointCDTW(), std::numeric_limits<distance_t>::max());
        for (size_t j = 0; j < points.size() - 1; ++j)
        {
            auto [dist, cloest_point] = segPointMatch(points[j], points[j + 1], query);
            if (dist < result.distance)
            {
                distance_t fraction = 0.0;
                if (cloest_point == points[j])
                {
                    fraction = 0.0;
                }
                else if (cloest_point == points[j + 1])
                {
                    fraction = 1.0;
                }
                else
                {
                    fraction = cloest_point.dist(points[j]) / (points[j].dist(points[j + 1]));
                }
                result = Boundary(j, fraction, cloest_point, dist);
            }
        }
        return result;
    }

    std::vector<Eigen::MatrixX3d> compute_matching()
    {

        find_overlap_curve();

        if (new_p1.size() < 2 || new_p2.size() < 2)
        {
            std::vector<Eigen::MatrixX3d> matching_pts_3d_(p1.size(), Eigen::MatrixX3d(0, 3));
            matching_info_.resize(p1.size(), std::vector<MatchingResult>());
            return matching_pts_3d_;
        }

        integralFrechet = std::make_shared<IntegralFrechet>(*curve1, *curve2, ParamMetric::L1, res);

        IntegralFrechet::MatchingResult result = integralFrechet->compute_matching();
        Points &matching = result.matching;
        std::vector<std::vector<MatchingResult>> matching_points = get_matching_points(matching, *curve1, *curve2);

        size_t N1 = matching_points.size();
        std::vector<Eigen::MatrixX3d> matching_pts_3d(N1);
        std::vector<std::vector<MatchingResult>> matching_info(N1);
        for (size_t i = 0; i < N1; ++i)
        {
            std::vector<Eigen::Vector3d> matching_pts_3d_i;
            for (size_t j = 0; j < matching_points[i].size(); ++j)
            {
                auto [idx, fraction] = matching_points[i][j];
                if (approx_zero(fraction))
                {
                    matching_pts_3d_i.push_back(Eigen::Vector3d(new_p2[idx].x, new_p2[idx].y, new_z2[idx]));
                    matching_info[i].push_back(std::make_pair(idx + boundary2.first.index, fraction));
                }
                else
                {
                    matching_pts_3d_i.push_back(
                        Eigen::Vector3d(new_p2[idx].x * (1 - fraction) + new_p2[idx + 1].x * fraction,
                                        new_p2[idx].y * (1 - fraction) + new_p2[idx + 1].y * fraction,
                                        new_z2[idx] * (1 - fraction) + new_z2[idx + 1] * fraction));
                    matching_info[i].push_back(std::make_pair(idx + boundary2.first.index, fraction));
                }
                //				std::cout << "1: " << i << " 2: " << idx << " " << new_p2[idx].x << "*" << (1 - fraction) << " + "
                //				<< new_p2[idx + 1].x << "*" << fraction << "=" << matching_pts_3d_i.back()[0] << std::endl;
            }
            matching_pts_3d[i] = Eigen::MatrixX3d(matching_pts_3d_i.size(), 3);
            for (size_t j = 0; j < matching_pts_3d_i.size(); ++j)
            {
                matching_pts_3d[i].row(j) = matching_pts_3d_i[j];
            }
        }

        //		Convert from new_p1 order to the original p1 order
        std::vector<Eigen::MatrixX3d> matching_pts_3d_(p1.size(), Eigen::MatrixX3d(0, 3));
        matching_info_.resize(p1.size(), std::vector<MatchingResult>());

        for (size_t i = 0; i < N1; ++i)
        {
            size_t origin_i = i + boundary1.first.index;
            matching_pts_3d_[origin_i] = matching_pts_3d[i];
            matching_info_[origin_i] = matching_info[i];
        }
        return matching_pts_3d_;
    }
};

std::pair<distance_t, Eigen::MatrixX2d> length_matching(Eigen::MatrixX2d const &points1,
                                                        Eigen::MatrixX2d const &points2, distance_t res = -1);

#endif
