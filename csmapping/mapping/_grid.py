"""Semantic grid voting, connected components, and flow-map initialization.

Adapted from VectorMapMerge (80897e6).
"""

from dataclasses import dataclass
from itertools import product
from typing import Dict, List, Optional, Tuple

import networkx as nx
import numpy as np
from scipy.spatial.distance import cdist
from shapely.geometry import LineString

from .labels import Label2Name, Name2Label
from ._raster import draw_polyline, find_pixels_in_bbox
from ._runtime import get_logger, mt_wrapper


@dataclass
class Grid2D:
    """A class to represent a 2D grid with observation count and confidence."""
    obs_num: int = 0
    confidence: float = 0.0

    def __add__(self, other: "Grid2D") -> "Grid2D":
        total = self.obs_num + other.obs_num
        confidence = (
            (self.confidence * self.obs_num + other.confidence * other.obs_num) / total
            if total != 0
            else 0.0
        )
        return self.__class__(obs_num=total, confidence=confidence)

    @staticmethod
    def world2grid(world: np.ndarray, grid_size: float) -> Tuple[int, int]:
        return tuple(np.round(np.array(world)[:2] / grid_size).astype(int))

    @staticmethod
    def grid2world(grid: Tuple[int, int], grid_size: float) -> np.ndarray:
        return np.array(grid) * grid_size

    @staticmethod
    def world2grid_batch(worlds: np.ndarray, grid_size) -> List[Tuple[int, int]]:
        worlds = worlds[:, :2]
        grids = np.round(worlds / grid_size).astype(int)
        return [tuple(grid) for grid in grids]

    @staticmethod
    def grid2world_batch(grids, grid_size):
        return np.array(grids)[:, :2] * grid_size

    @staticmethod
    def get_neighbors_8(grid: Tuple[int, int], width: int = 1) -> List[Tuple[int, int]]:
        ranges = [range(coord - width, coord + width + 1) for coord in grid]
        return [n for n in product(*ranges) if n != grid]


class UnionFind:
    def __init__(self, n):
        self.parent = list(range(n))
        self.rank = [0] * n

    def union(self, a, b):
        root_a = self.find(a)
        root_b = self.find(b)
        if root_a != root_b:
            if self.rank[root_a] > self.rank[root_b]:
                self.parent[root_b] = root_a
            else:
                self.parent[root_a] = root_b
                if self.rank[root_a] == self.rank[root_b]:
                    self.rank[root_b] += 1

    def find(self, a):
        if self.parent[a] != a:
            self.parent[a] = self.find(self.parent[a])
        return self.parent[a]


def clustering_based_on_connectivity(connect_mat):
    idx_list = list(range(connect_mat.shape[0]))
    n = len(idx_list)
    uf = UnionFind(n)
    for i in range(n):
        for j in range(i + 1, n):
            if connect_mat[i, j]:
                uf.union(i, j)

    # Group polylines by their root
    clusters = {}
    for i in range(n):
        root = idx_list[uf.find(i)]
        if root not in clusters:
            clusters[root] = []
        clusters[root].append(idx_list[i])

    return clusters


class BaseGridMap:
    """Base class for grid maps with common visualization methods."""

    def __init__(self, cfg, grid_type=Grid2D):
        self.grid_size = cfg.size
        self.grid_type = grid_type
        self.grid_map: Dict[Tuple[int, int], Grid2D] = {}
        self.logger = get_logger()


class GridMap(BaseGridMap):

    def __init__(self, cfg, grid_type=Grid2D):
        super().__init__(cfg, grid_type)
        self.anti_aliasing = cfg.anti_aliasing

    def add_polyline(self, polyline: np.ndarray, confidence: float = None):
        # polyline: [N, dim]
        grid_poly = self.grid_type.world2grid_batch(polyline, self.grid_size)
        all_rr, all_cc, all_vals = draw_polyline(grid_poly, self.anti_aliasing)
        all_vals = (
            all_vals if confidence is None else np.ones(len(all_vals)) * confidence
        )
        for rr, cc, val in zip(all_rr, all_cc, all_vals):
            grid = (rr, cc)
            if grid in self.grid_map:
                self.grid_map[grid] += self.grid_type(obs_num=1, confidence=val)
            else:
                self.grid_map[grid] = self.grid_type(obs_num=1, confidence=val)

    def add_polylines(self, polylines: List[np.ndarray], confidence: np.ndarray = None):
        confidence = np.ones(len(polylines)) if confidence is None else confidence
        for polyline, conf in zip(polylines, confidence):
            self.add_polyline(polyline, conf)

    def polylines2grids(
        self, polylines: List[np.ndarray], confidence: np.ndarray = None
    ):
        grid_polys = [
            (self.grid_type.world2grid_batch(poly, self.grid_size), False)
            for poly in polylines
        ]
        results = mt_wrapper(draw_polyline, grid_polys, parallel_mtd="none")
        # If confidence is given, use it to replace all_vals
        results = [
            (
                all_rr,
                all_cc,
                (
                    all_vals
                    if confidence is None
                    else np.ones(len(all_vals)) * confidence[poly_id]
                ),
            )
            for all_rr, all_cc, all_vals in results
        ]
        # Add observation counts and confidence of all grids to grid_map
        for poly_id, (all_rr, all_cc, all_vals) in enumerate(results):
            for rr, cc, val in zip(all_rr, all_cc, all_vals):
                grid = (rr, cc)
                if grid in self.grid_map:
                    self.grid_map[grid] += self.grid_type(obs_num=1, confidence=val)
                else:
                    self.grid_map[grid] = self.grid_type(obs_num=1, confidence=val)

        return results

    def to_worlds(self):
        points = self.grid_type.grid2world_batch(
            list(self.grid_map.keys()), self.grid_size
        )
        return points


@dataclass
class PolyGrid2D(Grid2D):
    """Extended 2D grid with polyline neighbor information."""
    neighbors: Optional[List[Tuple[int, int]]] = None

    def __add__(self, other: "PolyGrid2D") -> "PolyGrid2D":
        merged = super().__add__(other)
        merged.neighbors = list(set(self.neighbors or [] + (other.neighbors or [])))
        return merged


@dataclass
class SemGrid2D(Grid2D):

    obs_num: dict = None
    confidence: dict = None
    total_obs: int = 0
    labels: List[int] = None
    cluster_idx: List[Tuple[int, int]] = None

    def __add__(self, other):
        # Merge the keys of both dicts
        # all_keys = set(self.obs_num.keys()) | set(other.obs_num.keys())

        # Update the existing dicts instead of creating new ones
        for key in other.obs_num.keys():
            if key not in self.obs_num:
                # Key exists only in other
                self.obs_num[key] = other.obs_num[key]
                # Confidence accumulates by sum
                self.confidence[key] = other.confidence[key]
            elif key not in other.obs_num:
                # Key exists only in self; nothing to do
                continue
            else:
                # Key exists in both
                self_obs = self.obs_num[key]
                other_obs = other.obs_num[key]
                _total_obs = self_obs + other_obs

                self.obs_num[key] = _total_obs
                # Confidence accumulates like obs count (sum)
                self.confidence[key] = (
                    self.confidence.get(key, 0) + other.confidence[key]
                )

        self.total_obs += other.total_obs

        return self


class SemGridMap(GridMap):

    def __init__(
        self,
        cfg,
        grid_type=SemGrid2D,
    ):
        super(SemGridMap, self).__init__(cfg, grid_type=grid_type)

        self.grid_map: Dict[Tuple, SemGrid2D] = {}
        self.voting_mtd = cfg.voting_mtd
        self.bg_weight = cfg.bg_weight

    def rasterize_sem_polylines(
        self,
        polylines: List[np.ndarray],
        labels: List[int],
        bg_polygon: np.ndarray = None,
        confidence: np.ndarray = None,
    ):
        """
        Note: Only for one frame !!!
        Args:
            polylines: List of polylines, each polyline is a numpy array of shape [N, 2]
            labels: List of labels, each label is an integer
            confidence: List of confidence, each confidence is a float
            bg_polygon: corners of the background polygon, numpy array of shape [N, 2]
        """
        # draw polylines
        grid_polys = [
            self.grid_type.world2grid_batch(poly, self.grid_size) for poly in polylines
        ]
        if grid_polys == []:
            results = []
        else:
            results = [
                draw_polyline(grid_poly, self.anti_aliasing) for grid_poly in grid_polys
            ]

        # draw background polygon
        if bg_polygon is not None:
            corner_grids = self.grid_type.world2grid_batch(bg_polygon, self.grid_size)
            corner_grids = np.array(corner_grids)[:4]
            box_grids = find_pixels_in_bbox(corner_grids)
            box_grids = [(grid[0], grid[1]) for grid in box_grids]
            fore_grids = [
                (rr, cc)
                for all_rr, all_cc, _ in results
                for rr, cc in zip(all_rr, all_cc)
            ]
            # remove the foreground grids in the background polygon
            bg_grids = set(box_grids) - set(fore_grids)
            all_grids = set(box_grids) | set(fore_grids)

            # Prepare distance-based confidence in world coordinates
            center_world = np.mean(bg_polygon, axis=0)
            # max distance from center to box corners (world space)
            d_max = np.max(np.linalg.norm(bg_polygon - center_world, axis=1))
            d_max = float(d_max) if d_max > 1e-6 else 1.0

            def grid_confidence(grid_rc: Tuple[int, int]) -> float:
                gw = self.grid_type.grid2world(grid_rc, self.grid_size)
                d = np.linalg.norm(gw - center_world[:2])
                # ease-in (slow-to-fast) decay: t in [0,1] -> conf = 1 - 0.3 * t^2
                t = float(np.clip(d / d_max, 0.0, 1.0))
                conf = 1.0 - 0.3 * (t**2)
                return float(np.clip(conf, 0.7, 1.0))

        # add foreground grids
        grids_to_add = []
        for poly_id, (all_rr, all_cc, all_vals) in enumerate(results):
            label = labels[poly_id]
            for rr, cc in zip(all_rr, all_cc):
                grid = (rr, cc)
                # distance-based confidence for each newly added grid
                if self.voting_mtd == "over_bg_conf" and bg_polygon is not None:
                    val = grid_confidence(grid)
                else:
                    val = 1.0
                new_grid = self.grid_type(obs_num={label: 1}, confidence={label: val})
                grids_to_add.append((grid, new_grid))

        # add background grids
        for bg_grid in bg_grids:
            label = Name2Label["background"]
            val = grid_confidence(bg_grid) if self.voting_mtd == "over_bg_conf" and bg_polygon is not None else 1.0
            new_grid = self.grid_type(obs_num={label: 1}, confidence={label: val})
            grids_to_add.append((bg_grid, new_grid))

        # add empty grids
        for grid in all_grids:
            new_grid = self.grid_type(total_obs=1, obs_num={}, confidence={})
            grids_to_add.append((grid, new_grid))

        return grids_to_add

    def add_sem_frame(
        self,
        polylines: List[np.ndarray],
        labels: List[int],
        bg_polygon: np.ndarray = None,
        confidence: np.ndarray = None,
    ):
        grids_to_add = self.rasterize_sem_polylines(
            polylines, labels, bg_polygon, confidence
        )
        self.add_new_grids(grids_to_add)

    def add_new_grids(self, grids_to_add):
        new_grid_map: Dict[Tuple, SemGrid2D] = {}
        for grid, new_grid in grids_to_add:
            if grid in new_grid_map:
                new_grid_map[grid] += new_grid
            else:
                new_grid_map[grid] = new_grid
        for grid, new_grid in new_grid_map.items():
            if grid in self.grid_map:
                self.grid_map[grid] += new_grid
            else:
                self.grid_map[grid] = new_grid

    def get_labels(self, grid: Tuple[int, int]):
        if grid in self.grid_map:
            if self.voting_mtd == "over_bg":
                obs_num = self.grid_map[grid].obs_num
                obs_num_bg = obs_num.get(Name2Label["background"], 0)
                labels = [
                    label
                    for label in obs_num
                    if label != Name2Label["background"]
                    and obs_num[label] > obs_num_bg * self.bg_weight[Label2Name[label]]
                ]
                if len(labels) == 0:
                    return [Name2Label["background"]]
            elif self.voting_mtd == "over_bg_conf":
                # New method: compare foreground/background by accumulated confidence instead of obs count
                conf = self.grid_map[grid].confidence
                conf_bg = conf.get(Name2Label["background"], 0)
                labels = [
                    label
                    for label in conf
                    if label != Name2Label["background"]
                    and conf[label] > conf_bg * self.bg_weight[Label2Name[label]]
                ]
                if len(labels) == 0:
                    return [Name2Label["background"]]
            elif self.voting_mtd == "binary":
                obs_num = self.grid_map[grid].obs_num
                total_obs = self.grid_map[grid].total_obs
                labels = [
                    label
                    for label in obs_num
                    if obs_num[label] > (total_obs - obs_num[label]) * self.bg_weight
                    and label != Name2Label["background"]
                ]
                if len(labels) == 0:
                    return [Name2Label["background"]]
            elif self.voting_mtd == "max_normalize":
                obs_num = self.grid_map[grid].obs_num
                if len(obs_num) == 0:
                    return [Name2Label["background"]]

                sorted_labels = sorted(obs_num, key=obs_num.get, reverse=True)
                max_obs_num = obs_num[sorted_labels[0]]
                labels = [
                    label
                    for label in sorted_labels
                    if obs_num[label] / max_obs_num > 0.5
                ]
            else:
                raise ValueError(f"Unknown voting method: {self.voting_mtd}")
            return labels
        else:
            return [Name2Label["background"]]

    def to_worlds(self):
        if len(self.grid_map) == 0:
            return {}
        points = self.grid_type.grid2world_batch(
            list(self.grid_map.keys()), self.grid_size
        )
        labels = [self.get_labels(grid) for grid in self.grid_map.keys()]
        sem_point_cloud = {}
        for point, label in zip(points, labels):
            for l in label:
                name = Label2Name[l]
                if name not in sem_point_cloud:
                    sem_point_cloud[name] = []
                sem_point_cloud[name].append(point)
        for name in sem_point_cloud:
            sem_point_cloud[name] = np.array(sem_point_cloud[name])
        return sem_point_cloud

    def update_labels(self):
        # traverse all grids and update the labels
        for grid in self.grid_map:
            self.grid_map[grid].labels = self.get_labels(grid)

    def clustering_efficient(self):
        clusters = {}

        # Get all non-background class labels
        self.update_labels()
        all_labels = set()
        for grid, grid_data in self.grid_map.items():
            all_labels.update(grid_data.labels)
        all_labels.discard(Name2Label["background"])

        for label in all_labels:
            # Collect all grids of the current class
            label_grids = [
                grid for grid in self.grid_map if label in self.grid_map[grid].labels
            ]
            if not label_grids:
                continue

            use_cdist = False
            if use_cdist:
                # Build the grid coordinate array
                grid_coords = np.array(label_grids)

                # Build the connectivity matrix (Euclidean distance)
                n = len(label_grids)
                dist_threshold = np.sqrt(2)  # Max distance in the 8-neighborhood

                # Compute the distance matrix with scipy.spatial.distance.cdist
                dist_matrix = cdist(grid_coords, grid_coords)
                connect_mat = dist_matrix <= dist_threshold
                np.fill_diagonal(connect_mat, False)
            else:
                # Build the grid index
                grid_indices = {grid: i for i, grid in enumerate(label_grids)}

                # Build the connectivity matrix (adjacent grids only)
                n = len(label_grids)
                connect_mat = np.zeros((n, n), dtype=bool)

                # For each grid, check labeled grids in its 8-neighborhood
                for i, grid in enumerate(label_grids):
                    neighbors = self.grid_type.get_neighbors_8(grid)
                    for neighbor in neighbors:
                        j = grid_indices.get(neighbor)
                        if j is not None:  # Neighbor is also a labeled grid
                            connect_mat[i, j] = True

            # Cluster with clustering_based_on_connectivity
            clusters_indices = clustering_based_on_connectivity(connect_mat)

            # Renumber cluster IDs to be consecutive from 1
            new_clusters = {}
            for new_id, (_, indices) in enumerate(clusters_indices.items(), 1):
                new_clusters[new_id] = indices

            # Convert back to grid coordinates
            cls_name = Label2Name[label]
            clusters[cls_name] = {}
            for cluster_id, indices in new_clusters.items():
                cluster_grids = set()
                for idx in indices:
                    grid = label_grids[idx]
                    cluster_grids.add(grid)
                    if self.grid_map[grid].cluster_idx is None:
                        self.grid_map[grid].cluster_idx = [(label, cluster_id)]
                    else:
                        self.grid_map[grid].cluster_idx.append((label, cluster_id))
                clusters[cls_name][cluster_id] = cluster_grids

        return clusters


class GridFlowMap(GridMap):

    def __init__(self, cfg, grid_type=PolyGrid2D):
        super(GridFlowMap, self).__init__(cfg, grid_type=grid_type)
        self._graph = None  # Cache for the built graph
        self._weighted_graph = None  # Cache for the built weighted graph

    def find_the_best_path(self, polylines: List[np.ndarray]) -> np.ndarray:
        """
        User entry point: find the diameter, then find a path from diameter[0] to diameter[-1]
        that balances path length and observation count, and return this best path.

        For a loop, try to find the full loop, not only the diameter.
        """
        # 0. Build the graph
        self.build_graph(polylines)

        # 1. Find the diameter path
        diameter = self.find_longest_shortest_path()
        if len(diameter) <= 1:
            self.logger.debug("Diameter is trivial (empty or single node).")
            return np.array([])

        # 2. Diameter path endpoints
        nodeA, nodeB = diameter[0], diameter[-1]

        # 3. Find a path nodeA->nodeB that is "short and covers more high-obs grids"
        best_path = nx.shortest_path(
            self._weighted_graph, nodeA, nodeB, weight="weight"
        )

        return self.grid_type.grid2world_batch(best_path, self.grid_size)

        # 4. Try to find the other half of the loop
        # Convert the diameter to world coordinates
        diameter_world = self.grid_type.grid2world_batch(diameter, self.grid_size)

        # Use LineString and buffer to build a 0.5 m buffer around the diameter
        polyline_ls = LineString(diameter_world).buffer(0.5)
        polygon = np.array(polyline_ls.exterior.coords)
        grid_polygon = self.grid_type.world2grid_batch(polygon, self.grid_size)
        near_diameter_grids = set(
            [tuple(grid) for grid in find_pixels_in_bbox(grid_polygon).tolist()]
        )

        # All grids
        all_grids = set(self.grid_map.keys())

        # Remaining grids
        remaining_grids = all_grids - near_diameter_grids

        # If no grids remain, return best_path
        if not remaining_grids:
            # self.logger.debug(
            #     "No remaining grids after removing diameter vicinity. Returning best path only."
            # )
            return self.grid_type.grid2world_batch(best_path, self.grid_size)

        # Pick a diameter endpoint as start (the one with more observations)
        start_node = best_path[0]
        end_node = best_path[-1]

        if start_node in self.grid_map and end_node in self.grid_map:
            if self.grid_map[end_node].obs_num > self.grid_map[start_node].obs_num:
                best_path = best_path[::-1]  # Reverse best_path if the endpoints are swapped
                start_node, end_node = end_node, start_node

        # In the graph, find the longest shortest path from start_node to remaining_grids
        # First compute shortest paths from start_node to all nodes
        all_paths = nx.single_source_shortest_path(self._graph, start_node)

        # Keep only paths that end in remaining_grids
        valid_paths = {
            node: path for node, path in all_paths.items() if node in remaining_grids
        }

        if valid_paths:
            # Find the longest path
            farthest_node = max(valid_paths.items(), key=lambda x: len(x[1]))[0]
            other_half = valid_paths[farthest_node]

            # Concatenate directly, since other_half starts at start_node
            complete_path = (
                best_path[::-1] + other_half[1:]
            )  # Skip the first node of other_half; it should be start_node

            # self.logger.info(f"Complete path length: {len(complete_path)}")
            # Convert the full path to world coordinates
            return self.grid_type.grid2world_batch(complete_path, self.grid_size)

        # If no loop is found, return best_path
        return self.grid_type.grid2world_batch(best_path, self.grid_size)

    def build_graph(self, polylines: List[np.ndarray]):
        # Step 1: Write the polylines into the grid map
        results = self.polylines2grids(polylines)

        # Step 2: Build an unweighted graph from grid_map (all occupied grids)
        occupied = list(self.grid_map.keys())
        self._graph = nx.Graph()
        self._graph.add_nodes_from(occupied)

        # Add unweighted edges (8-neighborhood; 4-neighborhood also works)
        edges = (
            (i, j)
            for i in occupied
            for j in self.grid_type.get_neighbors_8(i)
            if j in self.grid_map
        )
        self._graph.add_edges_from(edges)

        # Step 3: Build a weighted graph from grid_map (all occupied grids)
        self._weighted_graph = nx.Graph()
        for u, v in self._graph.edges():
            weight = self._calculate_edge_weight(u, v)
            self._weighted_graph.add_edge(u, v, weight=weight)

    def _calculate_edge_weight(self, u: Tuple[int, int], v: Tuple[int, int]) -> float:
        obs_u = self.grid_map[u].obs_num
        obs_v = self.grid_map[v].obs_num
        spatial_dist = np.linalg.norm(np.array(u) - np.array(v))
        return self.obs_penalty((obs_u + obs_v) / 2) + spatial_dist

    def obs_penalty(self, obs_num, m=10):
        # Lower cost means a preferred edge: "more obs -> lower penalty -> lower cost -> preferred edge"

        pen = 1.0 - min(obs_num, m) / float(m)
        return pen

    def find_longest_shortest_path(self) -> List[Tuple[int, int]]:
        """
        Find the longest shortest path (diameter) of the graph. Assumes the graph is connected, so connected_components is not needed.
        If it is not connected, connected_components is needed.
        """

        # Step 1: Find the longest shortest path (graph diameter)
        #   In a connected graph, use double BFS (or Floyd-Warshall for the global max distance).
        #   Here: "find the farthest node from any node, then the farthest from that one".
        node_list = list(self._graph.nodes)
        if not node_list:
            return []

        # (a) Take any node
        start_node = node_list[0]

        # (b) Farthest node 1
        dist_1 = nx.single_source_shortest_path_length(self._graph, start_node)
        far_1 = max(dist_1, key=dist_1.get)

        # (c) From far_1, find farthest node 2
        dist_2 = nx.single_source_shortest_path_length(self._graph, far_1)
        far_2 = max(dist_2, key=dist_2.get)

        # (d) The path between far_1 and far_2 is a diameter
        diameter = nx.shortest_path(self._graph, far_1, far_2)
        return diameter
