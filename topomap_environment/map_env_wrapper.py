import logging
import os
import json
import io
import matplotlib.pyplot as plt
import random
import math
import geopandas as gpd
import pandas as pd
import numpy as np
import networkx as nx
import pickle
from PIL import Image, ImageDraw, ImageFont
import matplotlib.patheffects as PathEffects
from tqdm import tqdm
from rtree import index
from shapely.geometry import LineString, Point
from shapely.ops import linemerge, unary_union
from shapely.affinity import translate
from sklearn.cluster import DBSCAN
from typing import Tuple, Dict
from tptk.common.spatial_func import SPoint, distance
from tptk.common.mbr import MBR
from topology_construction.link_generation import VirtualLink
from utils.read_config import (
    coords_to_key,
    get_traj_usage_mode,
    is_flow_virtual_candidate_enabled,
    is_traj_flow_enabled,
    is_traj_visual_enabled,
    load_from_config,
    read_config,
)
from matplotlib.collections import LineCollection
from matplotlib.ticker import ScalarFormatter
from utils.read_image import choose_candidate_in_image, extract_features_from_image, decide_best_from_features
from utils.utils import haversine_distance
from utils.cycle_path_selection import canonical_edge_key, select_cycle_anchor_paths

_log = logging.getLogger(__name__)


def _config_float_value(key, default):
    raw = load_from_config(key, default)
    try:
        return float(raw)
    except Exception:
        return float(default)


class MapEnvWrapper:
    def __init__(self, env, traj_folder, cache_dir):
        self.env = env
        self.sim_step = 0
        self.llm_static_information = None
        self._support_profile_threshold_cache = None
        self._t_junction_auto_threshold_cache = None
        # self.reset()

        self.trajectories = []
        self.traj_index = index.Index()
        if cache_dir:
            self.cache_dir = cache_dir
        if traj_folder and is_traj_flow_enabled():
            if not os.path.exists(self.cache_dir):
                os.makedirs(self.cache_dir)
            self._smart_load_trajectories(traj_folder)

    def reset(self):
        self.env.reset()
        self.sim_step = 0
        self.llm_static_information = self.get_static_information()
        return self.llm_static_information

    def step(self, action):
        # Apply the TopoMapAgent action to the road graph before refreshing its summary.
        obs, reward, done, info = self.env.step(action)
        self.llm_static_information = self.get_static_information()
        return obs, reward, info, done

    def get_static_information(self):
        vector_map = self.env.vector_map
        road_graph = self.env.road_graph

        total_segments = len(vector_map)
        total_nodes = len(road_graph.nodes)

        return {
            "segment_summary": {
                "total": total_segments
            },
            "node_summary": {
                "total_nodes": total_nodes,
            },
            "step": self.sim_step,
            "road_graph": road_graph,
        }

    def _get_support_profile_thresholds(self):
        """
        Centralize support-profile thresholds so nearby-candidate discrimination
        can be tuned from config instead of being hard-coded in logic.

        The defaults here are intentionally looser than the previous values:
        we only want lateral-drift penalties to fire when a candidate is
        clearly offset from the dominant trajectory corridor, not merely when
        two nearby road hypotheses are a few meters apart.
        """
        if self._support_profile_threshold_cache is not None:
            return self._support_profile_threshold_cache

        config = read_config()

        def _float(name, default):
            try:
                return float(config.get(name, default))
            except Exception:
                return float(default)

        def _int(name, default):
            try:
                return int(config.get(name, default))
            except Exception:
                return int(default)

        thresholds = {
            "lateral_gate_m": _float("SUPPORT_PROFILE_LATERAL_GATE_M", 12.0),
            "point_stride": _int("SUPPORT_PROFILE_POINT_STRIDE", 2),
            "max_points_per_traj": _int("SUPPORT_PROFILE_MAX_POINTS_PER_TRAJ", 220),
            "max_total_points": _int("SUPPORT_PROFILE_MAX_TOTAL_POINTS", 50000),
            "min_region_support": _int("SUPPORT_PROFILE_MIN_REGION_SUPPORT", 5),
            "center_window_ratio": _float("SUPPORT_PROFILE_CENTER_WINDOW_RATIO", 0.12),
            "lateral_median_gate": _float("SUPPORT_PROFILE_LATERAL_MEDIAN_GATE", 30.0),
            "lateral_bias_gate": _float("SUPPORT_PROFILE_LATERAL_BIAS_GATE", 15.0),
            "directional_angle_gate_deg": _float("SUPPORT_PROFILE_DIRECTIONAL_ANGLE_GATE_DEG", 35.0),
            "support_bin_size_m": _float("SUPPORT_PROFILE_BIN_SIZE_M", 4.0),
            "min_support_trajs_for_risk": _int("SUPPORT_PROFILE_MIN_SUPPORT_TRAJS_FOR_RISK", 6),
            "borrowed_verified_ratio_gate": _float("SUPPORT_PROFILE_BORROWED_VERIFIED_RATIO_GATE", 0.2),
            "min_coverage_ratio_for_risk": _float("SUPPORT_PROFILE_MIN_COVERAGE_RATIO_FOR_RISK", 0.25),
            "short_connector_len_m": _float("SUPPORT_PROFILE_SHORT_CONNECTOR_LEN_M", 25.0),
            "short_connector_extension_m": _float("SUPPORT_PROFILE_SHORT_CONNECTOR_EXTENSION_M", 20.0),
        }
        self._support_profile_threshold_cache = thresholds
        return thresholds

    def _get_t_junction_auto_thresholds(self):
        if self._t_junction_auto_threshold_cache is not None:
            return self._t_junction_auto_threshold_cache

        config = read_config()

        def _float(name, default):
            try:
                return float(config.get(name, default))
            except Exception:
                return float(default)

        thresholds = {
            "max_gap_m": _float("T_JUNCTION_AUTO_MAX_GAP_M", 25.0),
            "min_gap_m": _float("T_JUNCTION_AUTO_MIN_GAP_M", 2.0),
            "extension_angle_gate_deg": _float("T_JUNCTION_AUTO_EXTENSION_ANGLE_DEG", 28.0),
            "perpendicular_gate_deg": _float("T_JUNCTION_AUTO_PERPENDICULAR_GATE_DEG", 25.0),
            "endpoint_margin_m": _float("T_JUNCTION_AUTO_ENDPOINT_MARGIN_M", 3.0),
            "dedup_dist_m": _float("T_JUNCTION_AUTO_DEDUP_DIST_M", 2.0),
            "corridor_max_length_m": _float("T_JUNCTION_AUTO_CORRIDOR_MAX_LENGTH_M", 80.0),
            "corridor_max_edges": int(_float("T_JUNCTION_AUTO_CORRIDOR_MAX_EDGES", 16.0)),
            "debug": str(config.get("T_JUNCTION_AUTO_DEBUG", "false")).strip().lower() in {"1", "true", "yes", "on"},
        }
        self._t_junction_auto_threshold_cache = thresholds
        return thresholds

    def _build_index_from_txt(self, folder, cache_file, index_base):
        """Parse trajectory files, split tracks at large jumps and persist their spatial index."""

        def _save_final_segments(points, threshold, current_idx):
            """Insert each continuous segment into the trajectory list and R-tree."""
            from shapely.geometry import LineString

            sub_group = [points[0]]
            for i in range(1, len(points)):
                p_prev = points[i - 1]
                p_curr = points[i]

                # The gap threshold is in degrees.
                dist = math.sqrt((p_curr[0] - p_prev[0]) ** 2 + (p_curr[1] - p_prev[1]) ** 2)

                if dist < threshold:
                    sub_group.append(p_curr)
                else:
                    # Split discontinuous trips before indexing.
                    if len(sub_group) >= 2:
                        ls = LineString(sub_group)
                        self.trajectories.append(ls)
                        self.traj_index.insert(current_idx, ls.bounds)
                        current_idx += 1
                    sub_group = [p_curr]

            if len(sub_group) >= 2:
                ls = LineString(sub_group)
                self.trajectories.append(ls)
                self.traj_index.insert(current_idx, ls.bounds)
                current_idx += 1

            return current_idx

        p = index.Property()
        p.overwrite = True
        self.traj_index = index.Index(index_base, properties=p)

        file_list = [f for f in os.listdir(folder) if f.endswith('.txt')]
        self.trajectories = []
        idx_count = 0

        BREAK_THRESHOLD = 0.001

        for file_name in tqdm(file_list, desc="Processing and Cutting Trajectories"):
            path = os.path.join(folder, file_name)
            with open(path, 'r') as f:
                current_pts = []
                for line in f:
                    line = line.strip()
                    if not line: continue

                    # Lines beginning with # separate trips.
                    if line.startswith('#'):
                        if len(current_pts) >= 2:
                            idx_count = _save_final_segments(current_pts, BREAK_THRESHOLD, idx_count)
                        current_pts = []
                        continue

                    # Read latitude first and store (longitude, latitude).
                    parts = line.split(',')
                    try:
                        new_p = (float(parts[2]), float(parts[1]))
                        current_pts.append(new_p)
                    except:
                        continue

                if len(current_pts) >= 2:
                    idx_count = _save_final_segments(current_pts, BREAK_THRESHOLD, idx_count)

        print(f">> [System] Saving binary cache to {cache_file}...")
        with open(cache_file, 'wb') as fb:
            pickle.dump(self.trajectories, fb)

        # Close the disk index before reopening it for queries.
        self.traj_index.close()
        self.traj_index = index.Index(index_base)

        print(f">> [System] Build success. Final segment count: {idx_count}")

    def _smart_load_trajectories(self, folder):
        """Load the local trajectory cache or build it from the source directory."""
        cache_file = os.path.join(self.cache_dir, "trajs_data.pkl")
        index_base = os.path.join(self.cache_dir, "rtree_index")  # The R-tree uses both .idx and .dat files.

        if os.path.exists(cache_file) and os.path.exists(index_base + ".idx"):
            print(f">> [System] Found cache! Loading pre-built trajectory index...")
            with open(cache_file, 'rb') as f:
                self.trajectories = pickle.load(f)
            self.traj_index = index.Index(index_base)
            print(f">> [System] Cache loaded. {len(self.trajectories)} segments ready.")
        else:
            print(f">> [System] No cache found or incomplete. Building from scratch...")
            self._build_index_from_txt(folder, cache_file, index_base)

    def get_road_graph(self):
        """Return the current road graph after any preprocessing edits."""
        if self.env.road_graph is None:
            raise ValueError("road_graph 未初始化，请先调用 env._load_map() 加载地图。")
        return self.env.road_graph

    # ###########################
    # Road graph tools for TopoMapAgent
    # ###########################
    def get_map_summary(self) -> Dict[str, int]:
        """Summarize road segments, nodes and dangling endpoints."""
        return self.llm_static_information

    def delete_segment(self, from_pt: Tuple[float, float], to_pt: Tuple[float, float], decimal: int = 6) -> str:
        """Dispatch a deletion through the map environment."""
        action = {"type": "delete", "from": from_pt, "to": to_pt, "decimal": decimal}
        self.step(action)
        return f"请求删除从 {from_pt} 到 {to_pt} 的段落"

    def save_map(self, path: str) -> str:
        """Save the current map as a shapefile."""
        saved = self.env.save_map_to_file(path)
        if not saved:
            raise RuntimeError(f"Failed to save map to {path}")
        return f"地图已保存至 {path}"

    def get_connect_option(self, path) -> str:
        """Load a rendered connection option for the vision model."""
        return self.env.load_connect_option(path)

    def get_shp(self):
        """Return the current vector layer and road graph."""
        return self.env.vector_map, self.env.road_graph

    def get_preview_connect_and_draw(self, base_node, candidate_node, out_path):
        """Preview a possible connection without applying it."""
        bbox = self.calculate_bbox_from_center(base_node)
        return self.env.preview_connect_and_draw(base_node, candidate_node, out_path, bbox)

    def calculate_bbox_from_center(self, node, radius_m=100.0):
        """Approximate a geographic bounding box around a point using a radius in metres."""
        center_lon, center_lat = node[0], node[1]
        # Adjust the longitude scale for latitude.
        lat_deg_per_m = 1 / 111320
        lon_deg_per_m = 1 / (111320 * math.cos(math.radians(center_lat)))

        delta_lat = radius_m * lat_deg_per_m
        delta_lon = radius_m * lon_deg_per_m

        bbox = (
            center_lon - delta_lon,
            center_lat - delta_lat,
            center_lon + delta_lon,
            center_lat + delta_lat
        )

        return bbox

    def _resolve_run_output_dir(self, sub_dir_name):
        base_dir = load_from_config("EXP_OUTPUT_DIR", "./topomap_environment/output")
        out_dir = os.path.join(base_dir, sub_dir_name)
        os.makedirs(out_dir, exist_ok=True)
        return out_dir

    def get_virtual_links_for_base_node(self, base_node, road_network, link_generator):
        """Generate virtual links for one base node using the road network spatial index."""
        collected_virtual_links  = []

        if road_network.degree(base_node) != 1:
            return collected_virtual_links

        lng, lat = base_node
        dead_end_pt = SPoint(lat, lng)

        u = list(road_network.adj[base_node])[0]
        v = base_node

        seg_coords = road_network[u][v]['coords']

        # Orient the last segment toward the endpoint.
        if seg_coords[0].lat == lat and seg_coords[0].lng == lng:
            last_edge_of_dead_end = (seg_coords[1], dead_end_pt)
        elif seg_coords[-1].lat == lat and seg_coords[-1].lng == lng:
            last_edge_of_dead_end = (seg_coords[-2], dead_end_pt)
        else:
            return collected_virtual_links

        bbox = self.calculate_bbox_from_center(base_node, link_generator.radius)
        min_lon, min_lat, max_lon, max_lat = bbox

        query_mbr = MBR(min_lat, min_lon, max_lat, max_lon)

        # The spatial query returns edge keys, each a pair of nodes.
        candidate_segments = road_network.range_query(query_mbr)

        candidate_segments = [
            seg for seg in candidate_segments
            if not (seg[0] == u and seg[1] == v) and not (seg[0] == v and seg[1] == u)
        ]

        for target_segment in candidate_segments:
            target_u, target_v = target_segment
            target_coords = road_network[target_u][target_v]['coords']

            # One segment may yield a projection and a ray intersection.
            possible_hits = link_generator.generate_all_possible_links(
                road_network, last_edge_of_dead_end, target_coords, (u, v), target_segment
            )
            for split_idx, split_offset in possible_hits:
                item_link = None
                item_link = VirtualLink(dead_end_pt, target_segment, split_idx, split_offset)
                if not link_generator.is_intersected_with_existing_edges(road_network, item_link, candidate_segments):
                    collected_virtual_links.append(item_link)

        # Keep the shortest link among similar directions.
        if collected_virtual_links:
            collected_virtual_links = link_generator.remove_similar_links_v2(road_network, collected_virtual_links)

        return collected_virtual_links

    def convert_virtual_links_to_candidates(self, base_node, virtual_links, road_network):
        """Convert virtual links into candidate records with landing coordinates and distances."""

        def cal_loc_along_line(a, b, rate):
            lat = a.lat + rate * (b.lat - a.lat)
            lng = a.lng + rate * (b.lng - a.lng)
            return SPoint(lat, lng)

        candidates = []

        for idx, virtual_link in enumerate(virtual_links):
            target_u, target_v = virtual_link.target_segment
            target_coords = road_network[target_u][target_v]['coords']

            connection_point = cal_loc_along_line(
                target_coords[virtual_link.split_edge_idx],
                target_coords[virtual_link.split_edge_idx + 1],
                virtual_link.split_edge_offset
            )
            lng, lat = base_node
            dead_end_pt = SPoint(lat, lng)
            dist_to_base = distance(dead_end_pt, connection_point)
            if dist_to_base < 2:
                _log.debug("Skipping a candidate at the seed location.")
                continue

            connection_lnglat = (connection_point.lng, connection_point.lat)
            dist = distance(virtual_link.end_node, connection_point)

            candidates.append({
                "id": idx,
                "coordinates": list(connection_lnglat),
                "distance_m": dist,
                "virtual_link_info": {
                    "target_segment": [list(virtual_link.target_segment[0]), list(virtual_link.target_segment[1])],
                    "split_edge_idx": virtual_link.split_edge_idx,
                    "split_edge_offset": virtual_link.split_edge_offset
                }
                # "preview_image_path": pic_result["image_path"],
                # "preview_image_url": pic_result["image_url"]
            })

        return candidates

    def clean_map_noise(self, threshold, run_merge=True, merge_dist_m=2.0):
        """Remove short isolated components and iteratively prune dangling spurs.

        Keep source row IDs until all deletions are collected, then rebuild the graph."""
        try:
            ISLAND_LENGTH = float(threshold) if threshold is not None else 20.0
        except Exception:
            ISLAND_LENGTH = 20.0
        if ISLAND_LENGTH <= 0:
            ISLAND_LENGTH = 20.0
        SPUR_LENGTH = 15
        CHAIN_SPUR_MAX_LENGTH = 25.0
        SPUR_EXTENSION_ANGLE_GATE_DEG = float(load_from_config("SPUR_EXTENSION_ANGLE_GATE_DEG", 15.0) or 15.0)
        SPUR_EXTENSION_MIN_NEIGHBOR_LEN_M = float(load_from_config("SPUR_EXTENSION_MIN_NEIGHBOR_LEN_M", 5.0) or 5.0)

        G = self.env.road_graph
        if G is None:
            return {
                "removed_islands_count": 0,
                "removed_spurs_count": 0,
                "removed_chain_spurs_count": 0,
                "protected_spur_extension_count": 0,
                "spur_extension_angle_gate_deg": SPUR_EXTENSION_ANGLE_GATE_DEG,
                "total_edges_removed": 0,
                "protected_islands_count": 0,
                "merged_dead_end_groups": 0,
                "merged_dead_end_nodes": 0,
                "merge_updated_rows": 0,
                "merged_groups_detail": []
            }

        merge_stats = {
            "merged_group_count": 0,
            "merged_endpoint_count": 0,
            "updated_row_count": 0,
            "merged_groups_detail": []
        }
        # Preprocessing order:
        # 1) merge nearby dead-end nodes (<=2m)
        # 2) clean isolated fragments/spurs
        if run_merge:
            merge_stats = self.merge_nearby_dead_end_nodes(max_merge_dist_m=float(merge_dist_m))
            if merge_stats.get("merged_group_count", 0) > 0:
                print(
                    ">> [PreClean] Nearby dead-end merge: "
                    f"groups={merge_stats.get('merged_group_count', 0)}, "
                    f"merged_endpoints={merge_stats.get('merged_endpoint_count', 0)}, "
                    f"updated_rows={merge_stats.get('updated_row_count', 0)}"
                )
        # Merging endpoints can replace the graph.
        G = self.env.road_graph
        if G is None:
            return {
                "removed_islands_count": 0,
                "removed_spurs_count": 0,
                "removed_chain_spurs_count": 0,
                "protected_spur_extension_count": 0,
                "spur_extension_angle_gate_deg": SPUR_EXTENSION_ANGLE_GATE_DEG,
                "total_edges_removed": 0,
                "protected_islands_count": 0,
                "merged_dead_end_groups": merge_stats.get("merged_group_count", 0),
                "merged_dead_end_nodes": merge_stats.get("merged_endpoint_count", 0),
                "merge_updated_rows": merge_stats.get("updated_row_count", 0),
                "merged_groups_detail": merge_stats.get("merged_groups_detail", [])
            }

        edges_to_remove_fids = set()
        protected_islands_count = 0

        # Identify short isolated components before pruning spurs.
        components = list(nx.connected_components(G))
        island_count = 0

        for comp in components:
            comp_edges = list(G.edges(comp, data=True))
            total_len = 0.0

            for u, v, data in comp_edges:
                edge_len = data['length'] if data else 0
                total_len += edge_len

            if total_len < ISLAND_LENGTH:
                island_count += 1
                for u, v, data in G.edges(comp, data=True):
                    if 'fid' in data:
                        edges_to_remove_fids.add(data['fid'])

        spur_count = 0
        chain_spur_count = 0
        protected_spur_extension_count = 0
        original_degree = dict(G.degree())

        def _edge_payload(u, v):
            data = G.get_edge_data(u, v)
            if isinstance(data, dict) and 0 in data:
                data = data[0]
            return data or {}

        def _edge_key(u, v):
            return tuple(sorted((u, v)))

        def _geometry_endpoints(geom):
            if geom is None or geom.is_empty:
                return None
            line = None
            if geom.geom_type == "LineString":
                line = geom
            elif geom.geom_type == "MultiLineString":
                geoms = [g for g in geom.geoms if g is not None and not g.is_empty]
                if geoms:
                    line = max(geoms, key=lambda g: getattr(g, "length", 0.0))
            if line is None:
                return None
            coords = list(line.coords)
            if len(coords) < 2:
                return None
            return tuple(coords[0]), tuple(coords[-1])

        def _same_or_reverse_endpoints(endpoints_a, endpoints_b, tol_m=1.0):
            if endpoints_a is None or endpoints_b is None:
                return False
            a0, a1 = endpoints_a
            b0, b1 = endpoints_b
            same_direction = (
                    self._point_distance_m(a0, b0) <= float(tol_m)
                    and self._point_distance_m(a1, b1) <= float(tol_m)
            )
            reverse_direction = (
                    self._point_distance_m(a0, b1) <= float(tol_m)
                    and self._point_distance_m(a1, b0) <= float(tol_m)
            )
            return same_direction or reverse_direction

        def _expand_duplicate_edge_fids(fids_to_remove):
            vector_map = getattr(self.env, "vector_map", None)
            if vector_map is None or vector_map.empty or not fids_to_remove:
                return set(fids_to_remove), 0

            expanded = set(fids_to_remove)
            target_endpoints = []
            for fid_to_remove in list(fids_to_remove):
                if fid_to_remove not in vector_map.index:
                    continue
                endpoints = _geometry_endpoints(vector_map.at[fid_to_remove, "geometry"])
                if endpoints is not None:
                    target_endpoints.append(endpoints)

            if not target_endpoints:
                return expanded, 0

            added = 0
            for row_idx, row in vector_map.iterrows():
                if row_idx in expanded:
                    continue
                endpoints = _geometry_endpoints(row.geometry)
                if endpoints is None:
                    continue
                if any(_same_or_reverse_endpoints(endpoints, target) for target in target_endpoints):
                    expanded.add(row_idx)
                    added += 1
            return expanded, added

        def _edge_axis_deg(from_node, to_node):
            dx, dy = self._lonlat_to_local_xy_m(to_node, from_node)
            if abs(dx) < 1e-9 and abs(dy) < 1e-9:
                return None
            return (math.degrees(math.atan2(dy, dx)) + 360.0) % 180.0

        def _unit_vec_from(anchor_node, target_node):
            dx, dy = self._lonlat_to_local_xy_m(target_node, anchor_node)
            norm = math.sqrt(dx * dx + dy * dy)
            if norm < 1e-9:
                return None
            return dx / norm, dy / norm

        def _corridor_direction_vec(anchor_node, first_node, ignored_edges, lookahead_m=25.0):
            direction = _unit_vec_from(anchor_node, first_node)
            if direction is None:
                return None

            prev = anchor_node
            cur = first_node
            total_dx = 0.0
            total_dy = 0.0
            traveled = 0.0
            visited = {anchor_node}
            ignored_edges = ignored_edges or set()

            while True:
                edge_len = self._point_distance_m(prev, cur)
                take_len = min(edge_len, max(0.0, float(lookahead_m) - traveled))
                step_vec = _unit_vec_from(prev, cur)
                if step_vec is not None and take_len > 0.0:
                    total_dx += step_vec[0] * take_len
                    total_dy += step_vec[1] * take_len
                    traveled += take_len
                if traveled >= float(lookahead_m):
                    break
                if cur in visited:
                    break
                visited.add(cur)
                if int(G.degree(cur)) != 2:
                    break
                next_nodes = [
                    nb for nb in G.neighbors(cur)
                    if nb != prev and _edge_key(cur, nb) not in ignored_edges
                ]
                if len(next_nodes) != 1:
                    break
                prev, cur = cur, next_nodes[0]

            norm = math.sqrt(total_dx * total_dx + total_dy * total_dy)
            if norm < 1e-9:
                return direction
            return total_dx / norm, total_dy / norm

        def _vec_axis_deg(vec):
            if vec is None:
                return None
            return (math.degrees(math.atan2(vec[1], vec[0])) + 360.0) % 180.0

        def _spur_overlaps_main_side(anchor_node, spur_next_node, main_vec, same_side_gate_m=1.0):
            spur_vec = _unit_vec_from(anchor_node, spur_next_node)
            if spur_vec is None or main_vec is None:
                return True
            projection = spur_vec[0] * main_vec[0] + spur_vec[1] * main_vec[1]
            return projection >= float(same_side_gate_m) / max(self._point_distance_m(anchor_node, spur_next_node), 1e-6)

        def _is_extension_spur_protected(anchor_node, spur_next_node, ignored_edges):
            spur_axis = _edge_axis_deg(anchor_node, spur_next_node)
            if spur_axis is None:
                return False
            ignored_edges = ignored_edges or set()
            has_opposite_extension = False
            for candidate_node in G.neighbors(anchor_node):
                if candidate_node == spur_next_node:
                    continue
                if _edge_key(anchor_node, candidate_node) in ignored_edges:
                    continue
                candidate_data = _edge_payload(anchor_node, candidate_node)
                candidate_len = float(candidate_data.get("length", self._point_distance_m(anchor_node, candidate_node)))
                if candidate_len < SPUR_EXTENSION_MIN_NEIGHBOR_LEN_M:
                    continue
                candidate_vec = _corridor_direction_vec(anchor_node, candidate_node, ignored_edges)
                candidate_axis = _vec_axis_deg(candidate_vec)
                if candidate_axis is None:
                    continue
                if self._axial_angle_diff_deg(spur_axis, candidate_axis) <= SPUR_EXTENSION_ANGLE_GATE_DEG:
                    if _spur_overlaps_main_side(anchor_node, spur_next_node, candidate_vec):
                        return False
                    has_opposite_extension = True
            return has_opposite_extension

        def _chain_node_next_to_anchor(chain):
            anchor = chain["anchor_node"]
            for u, v in reversed(chain["edges"]):
                if u == anchor:
                    return v
                if v == anchor:
                    return u
            return None

        def _trace_dangling_spur_chain(start_node):
            if G.degree(start_node) != 1:
                return None
            chain_edges = []
            chain_fids = []
            total_len = 0.0
            prev = None
            cur = start_node
            visited_nodes = {start_node}
            visited_edge_keys = set()

            while True:
                neighbors = [nb for nb in G.neighbors(cur) if nb != prev]
                if len(neighbors) != 1:
                    return None
                nxt = neighbors[0]
                edge_key = tuple(sorted((cur, nxt)))
                if edge_key in visited_edge_keys:
                    return None
                visited_edge_keys.add(edge_key)

                data = _edge_payload(cur, nxt)
                fid = data.get("fid")
                if fid is None:
                    return None
                edge_len = float(data.get("length", self._point_distance_m(cur, nxt)))
                total_len += edge_len
                if total_len > CHAIN_SPUR_MAX_LENGTH:
                    return None

                chain_edges.append((cur, nxt))
                chain_fids.append(fid)

                if int(original_degree.get(nxt, G.degree(nxt))) >= 3:
                    if len(chain_fids) < 2:
                        return None
                    return {
                        "start_node": start_node,
                        "anchor_node": nxt,
                        "fids": chain_fids,
                        "edges": chain_edges,
                        "length_m": total_len,
                    }

                current_degree = G.degree(nxt)
                if current_degree != 2:
                    return None
                if nxt in visited_nodes:
                    return None
                visited_nodes.add(nxt)
                prev, cur = cur, nxt

        # Previous removals may expose new endpoints.
        # Exclude nodes already marked for removal in the first pass.
        nodes_to_check = [n for n, d in G.degree() if d == 1]

        while nodes_to_check:
            node = nodes_to_check.pop(0)

            if G.degree(node) != 1:
                continue

            neighbors = list(G.neighbors(node))
            if not neighbors: continue
            neighbor = neighbors[0]

            chain = _trace_dangling_spur_chain(node)
            if chain is not None:
                ignored_edges = {_edge_key(u, v) for u, v in chain["edges"]}
                spur_next_node = _chain_node_next_to_anchor(chain)
                if (
                        not any(fid_to_remove in edges_to_remove_fids for fid_to_remove in chain["fids"])
                        and spur_next_node is not None
                        and _is_extension_spur_protected(chain["anchor_node"], spur_next_node, ignored_edges)
                ):
                    protected_spur_extension_count += len(chain["fids"])
                    continue
                chain_removed = False
                for u, v in chain["edges"]:
                    if G.has_edge(u, v):
                        G.remove_edge(u, v)
                        chain_removed = True
                if chain_removed:
                    for fid_to_remove in chain["fids"]:
                        edges_to_remove_fids.add(fid_to_remove)
                    spur_count += len(chain["fids"])
                    chain_spur_count += 1
                    anchor = chain["anchor_node"]
                    if anchor in G and G.degree(anchor) == 1:
                        nodes_to_check.append(anchor)
                    continue

            edge_data = _edge_payload(node, neighbor)
            fid = edge_data.get('fid')

            if fid in edges_to_remove_fids:
                G.remove_edge(node, neighbor)
                if G.degree(neighbor) == 1:
                    nodes_to_check.append(neighbor)
                continue

            seg_len = edge_data['length'] if edge_data else 0
            if (
                    seg_len < SPUR_LENGTH
                    # and G.degree(neighbor) >= 3
                    and G.degree(node) == 1
                    and original_degree[neighbor] >= 3
            ):
                if fid is not None:
                    if _is_extension_spur_protected(neighbor, node, {_edge_key(node, neighbor)}):
                        protected_spur_extension_count += 1
                        continue
                    edges_to_remove_fids.add(fid)
                    spur_count += 1

                    # Update the working graph so subsequent degree checks see each removal.
                    G.remove_edge(node, neighbor)

                    # Pruning may expose a new degree-one neighbour.
                    if G.degree(neighbor) == 1:
                        nodes_to_check.append(neighbor)

        edges_to_remove_fids, duplicate_removed_count = _expand_duplicate_edge_fids(edges_to_remove_fids)
        removed_total = len(edges_to_remove_fids)
        if protected_spur_extension_count > 0:
            print(
                ">> [MapClean] Protected "
                f"{protected_spur_extension_count} spur edge(s) as straight extensions "
                f"(angle <= {SPUR_EXTENSION_ANGLE_GATE_DEG:.1f} deg)."
            )
        if removed_total > 0:
            print(f"[MapClean] Found {island_count} isolated components and {spur_count} spurs.")
            if duplicate_removed_count > 0:
                print(
                    ">> [MapClean] Also removed "
                    f"{duplicate_removed_count} same/reverse duplicate edge record(s)."
                )
            print(f"[MapClean] Removing {removed_total} segments.")

            # Feature IDs still match row indices here.
            try:
                indices_to_drop = list(edges_to_remove_fids)
                self.env.vector_map = self.env.vector_map.drop(index=indices_to_drop)
                _log.debug(f"[MapClean] Removed {len(indices_to_drop)} rows.")
            except KeyError as e:
                print(f"[Error] Could not remove rows. Missing index {e}")

            # Rebuild the graph after reindexing.
            self.env.vector_map = self.env.vector_map.reset_index(drop=True)
            self.env.road_graph = self.env._build_topology_graph(self.env.vector_map)
        else:
            print("[MapClean] No noise detected.")

        return {
            "removed_islands_count": island_count,
            "removed_spurs_count": spur_count,
            "removed_chain_spurs_count": chain_spur_count,
            "protected_spur_extension_count": protected_spur_extension_count,
            "spur_extension_angle_gate_deg": SPUR_EXTENSION_ANGLE_GATE_DEG,
            "total_edges_removed": removed_total,
            "protected_islands_count": protected_islands_count,
            "merged_dead_end_groups": merge_stats.get("merged_group_count", 0),
            "merged_dead_end_nodes": merge_stats.get("merged_endpoint_count", 0),
            "merge_updated_rows": merge_stats.get("updated_row_count", 0),
            "merged_groups_detail": merge_stats.get("merged_groups_detail", [])
        }

    def clean_micro_structures(
            self,
            micro_edge_len_m=5.0,
            micro_cycle_area_m2=600.0,
            hard_cycle_area_m2=6.0
    ):
        """
        Clean abnormal micro geometry before candidate generation:
        1) tiny closed cycles (graph-level and single-geometry loop)
        2) tiny zigzag chains inside polylines
        """
        gdf = self.env.vector_map
        G = self.env.road_graph
        if gdf is None or len(gdf) == 0 or G is None:
            return {
                "candidate_cycle_count": 0,
                "cycle_iterations_run": 0,
                "cycle_max_iterations": 0,
                "pruned_cycle_count": 0,
                "pruned_cycle_edge_count": 0,
                "simplified_row_count": 0,
                "removed_zigzag_vertex_count": 0,
                "removed_row_count": 0,
                "micro_edge_len_m": float(micro_edge_len_m),
                "note": "Empty map or graph. Nothing to clean."
            }

        micro_edge_len_m = max(0.5, float(micro_edge_len_m))
        micro_cycle_area_m2 = max(float(micro_cycle_area_m2), hard_cycle_area_m2)
        hard_cycle_area_m2 = max(0.1, float(hard_cycle_area_m2))

        cycle_edge_fids_to_drop = set()
        cycle_records = []
        removed_line_coords = []
        adjusted_line_records = []

        def _geom_to_coord_lists(geom):
            if geom is None or geom.is_empty:
                return []
            if geom.geom_type == "LineString":
                return [[list(pt) for pt in geom.coords]]
            if geom.geom_type == "MultiLineString":
                out = []
                for g in geom.geoms:
                    out.append([list(pt) for pt in g.coords])
                return out
            return []

        def _edge_data_uv(graph, u, v):
            data = graph.get_edge_data(u, v)
            if isinstance(data, dict) and 0 in data:
                data = data[0]
            return data or {}

        work_gdf = gdf.copy()
        work_G = G
        total_candidate_cycle_count = 0
        cycle_iterations_run = 0
        max_cycle_iterations = 8

        for cycle_iteration in range(max_cycle_iterations):
            cycles = nx.cycle_basis(work_G)
            total_candidate_cycle_count += len(cycles)
            iteration_drop_fids = set()
            cycle_iterations_run = cycle_iteration + 1

            for cyc in cycles:
                if len(cyc) < 3:
                    continue
                ring_nodes = cyc + [cyc[0]]
                area_m2 = self._ring_area_m2(ring_nodes)
                edge_lengths = []
                valid_cycle = True
                for i in range(len(cyc)):
                    u = cyc[i]
                    v = cyc[(i + 1) % len(cyc)]
                    ed = _edge_data_uv(work_G, u, v)
                    if not ed:
                        valid_cycle = False
                        break
                    length_m = float(ed.get("length", self._point_distance_m(u, v)))
                    edge_lengths.append(length_m)

                if not valid_cycle or not edge_lengths:
                    continue

                max_len = max(edge_lengths)
                is_hard_cycle = area_m2 <= hard_cycle_area_m2
                is_soft_cycle = area_m2 <= micro_cycle_area_m2

                if not (is_hard_cycle or is_soft_cycle):
                    continue

                # Build edge infos for strategy decision.
                edge_infos = []
                for i in range(len(cyc)):
                    u = cyc[i]
                    v = cyc[(i + 1) % len(cyc)]
                    ed = _edge_data_uv(work_G, u, v)
                    fid = ed.get("fid")
                    if fid is None:
                        continue
                    geom = work_gdf.at[fid, "geometry"] if fid in work_gdf.index else None
                    info = {
                        "u": u,
                        "v": v,
                        "edge_key": canonical_edge_key(u, v),
                        "fid": fid,
                        "length_m": float(ed.get("length", self._point_distance_m(u, v))),
                        "geometry": geom
                    }
                    edge_infos.append(info)

                if not edge_infos:
                    continue

                def _outside_neighbors(node, cycle_set):
                    return [nb for nb in work_G.neighbors(node) if nb not in cycle_set]

                resolution = select_cycle_anchor_paths(
                    cycle_nodes=cyc,
                    edge_infos=edge_infos,
                    external_neighbors_fn=_outside_neighbors,
                )
                strategy = resolution.get("strategy", "skip")
                drop_keys = set(resolution.get("drop_edge_keys", set()))
                keep_keys = set(resolution.get("keep_edge_keys", set()))
                drop_fids = {
                    e["fid"] for e in edge_infos
                    if canonical_edge_key(e["u"], e["v"]) in drop_keys
                }
                drop_fids = drop_fids - cycle_edge_fids_to_drop - iteration_drop_fids
                keep_path_fids = sorted([
                    e["fid"] for e in edge_infos
                    if canonical_edge_key(e["u"], e["v"]) in keep_keys
                ])

                if not drop_fids:
                    continue

                iteration_drop_fids.update(drop_fids)
                cycle_records.append({
                    "type": "graph_cycle",
                    "iteration": int(cycle_iteration + 1),
                    "strategy": strategy,
                    "node_count": len(cyc),
                    "anchor_count": int(resolution.get("anchor_count", 0)),
                    "area_m2": round(area_m2, 3),
                    "max_edge_m": round(max_len, 3),
                    "all_fids": sorted(list({e["fid"] for e in edge_infos})),
                    "drop_fids": sorted(list(drop_fids)),
                    "keep_path_fids": keep_path_fids
                })

            if not iteration_drop_fids:
                print(
                    f"[MicroClean] cycle iteration {cycle_iteration + 1}: "
                    f"candidate_cycles={len(cycles)}, dropped_edges=0; fixed point reached."
                )
                break

            for fid in sorted(iteration_drop_fids):
                cycle_edge_fids_to_drop.add(fid)
                if fid in work_gdf.index:
                    removed_geom = work_gdf.at[fid, "geometry"]
                    removed_line_coords.extend(_geom_to_coord_lists(removed_geom))

            work_gdf = work_gdf.drop(index=list(iteration_drop_fids), errors="ignore").copy()
            print(
                f"[MicroClean] cycle iteration {cycle_iteration + 1}: "
                f"candidate_cycles={len(cycles)}, dropped_edges={len(iteration_drop_fids)}, "
                f"drop_fids={sorted(list(iteration_drop_fids))[:50]}"
            )
            if len(work_gdf) == 0:
                break
            work_G = self.env._build_topology_graph(work_gdf)

        removed_rows_extra = set()
        simplified_row_count = 0
        removed_zigzag_vertex_count = 0
        single_geom_loop_count = 0

        for idx, row in work_gdf.iterrows():
            geom = row.get("geometry")
            if geom is None or not isinstance(geom, LineString):
                continue
            coords = list(geom.coords)
            if len(coords) < 2:
                removed_rows_extra.add(idx)
                continue

            # Single-geometry tiny loop: only when start/end are truly identical.
            if len(coords) >= 4 and tuple(coords[0]) == tuple(coords[-1]):
                area_m2 = self._ring_area_m2(coords)
                max_seg = self._max_segment_length_m(coords)
                if area_m2 <= micro_cycle_area_m2:
                    removed_rows_extra.add(idx)
                    single_geom_loop_count += 1
                    removed_line_coords.extend(_geom_to_coord_lists(geom))
                    cycle_records.append({
                        "type": "single_geom_loop",
                        "row_index": int(idx),
                        "area_m2": round(area_m2, 3),
                        "max_edge_m": round(max_seg, 3)
                    })
                    continue

            new_coords, removed_cnt = self._simplify_micro_zigzag_coords(coords, micro_edge_len_m)
            if removed_cnt > 0:
                removed_zigzag_vertex_count += removed_cnt
                if len(new_coords) >= 2:
                    adjusted_line_records.append({
                        "row_index": int(idx),
                        "before_coords": [list(pt) for pt in coords],
                        "after_coords": [list(pt) for pt in new_coords],
                        "removed_vertex_count": int(removed_cnt),
                    })
                    work_gdf.at[idx, "geometry"] = LineString(new_coords)
                    if "length" in work_gdf.columns:
                        work_gdf.at[idx, "length"] = self._polyline_length_m(new_coords)
                    simplified_row_count += 1
                else:
                    removed_rows_extra.add(idx)

        if removed_rows_extra:
            work_gdf = work_gdf.drop(index=list(removed_rows_extra), errors="ignore")

        pruned_cycle_edge_count = len(cycle_edge_fids_to_drop) + single_geom_loop_count
        removed_row_count = len(removed_rows_extra)
        pruned_cycle_count = len(cycle_records)

        if pruned_cycle_edge_count > 0 or simplified_row_count > 0 or removed_row_count > 0:
            self.env.vector_map = work_gdf.reset_index(drop=True)
            self.env.road_graph = self.env._build_topology_graph(self.env.vector_map)

        return {
            "candidate_cycle_count": int(total_candidate_cycle_count),
            "cycle_iterations_run": int(cycle_iterations_run),
            "cycle_max_iterations": int(max_cycle_iterations),
            "pruned_cycle_count": pruned_cycle_count,
            "pruned_cycle_edge_count": pruned_cycle_edge_count,
            "simplified_row_count": simplified_row_count,
            "removed_zigzag_vertex_count": removed_zigzag_vertex_count,
            "removed_row_count": removed_row_count,
            "micro_edge_len_m": float(micro_edge_len_m),
            "micro_cycle_area_m2": float(micro_cycle_area_m2),
            "hard_cycle_area_m2": float(hard_cycle_area_m2),
            "records": cycle_records[:2000],
            "vis_records": {
                "removed_lines": removed_line_coords[:2000],
                "adjusted_lines": adjusted_line_records[:2000],
            },
            "note": "Micro structures cleaned: tiny cycles removed and tiny zigzags simplified."
        }

    def merge_nearby_dead_end_nodes(self, max_merge_dist_m=2.0):
        """
        Merge very close dead-end nodes (degree=1) before noise cleaning.
        Rule intentionally simple per requirement: only distance gate (<=2m).
        """
        report = {
            "merged_group_count": 0,
            "merged_endpoint_count": 0,
            "updated_row_count": 0,
            "dropped_row_count": 0,
            "merged_groups_detail": []
        }

        G = self.env.road_graph
        gdf = self.env.vector_map
        if G is None or gdf is None or len(gdf) == 0:
            return report

        dead_end_nodes = [n for n, d in G.degree() if d == 1]
        if len(dead_end_nodes) < 2:
            return report

        lat_ref = sum(pt[1] for pt in dead_end_nodes) / len(dead_end_nodes)
        lat_step = max_merge_dist_m / 111320.0
        lon_step = max_merge_dist_m / (111320.0 * max(abs(math.cos(math.radians(lat_ref))), 1e-3))
        if lat_step <= 0 or lon_step <= 0:
            return report

        # Union-Find over dead-end endpoints by <=2m
        n = len(dead_end_nodes)
        parent = list(range(n))
        rank = [0] * n

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(a, b):
            ra, rb = find(a), find(b)
            if ra == rb:
                return
            if rank[ra] < rank[rb]:
                parent[ra] = rb
            elif rank[ra] > rank[rb]:
                parent[rb] = ra
            else:
                parent[rb] = ra
                rank[ra] += 1

        cell_map = {}
        for i, pt in enumerate(dead_end_nodes):
            cx = int(math.floor(pt[0] / lon_step))
            cy = int(math.floor(pt[1] / lat_step))

            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for j in cell_map.get((cx + dx, cy + dy), []):
                        if self._point_distance_m(pt, dead_end_nodes[j]) <= max_merge_dist_m:
                            union(i, j)

            cell_map.setdefault((cx, cy), []).append(i)

        groups = {}
        for i in range(n):
            r = find(i)
            groups.setdefault(r, []).append(i)

        merge_groups = [grp for grp in groups.values() if len(grp) >= 2]
        if not merge_groups:
            return report

        endpoint_remap = {}
        merged_endpoint_count = 0
        for grp in merge_groups:
            rep_lon = float(sum(dead_end_nodes[idx][0] for idx in grp) / len(grp))
            rep_lat = float(sum(dead_end_nodes[idx][1] for idx in grp) / len(grp))
            rep = (rep_lon, rep_lat)
            members = [dead_end_nodes[idx] for idx in grp]
            for idx in grp:
                endpoint_remap[dead_end_nodes[idx]] = rep
            merged_endpoint_count += len(grp)

            # detail for debug/reporting
            max_member_dist_m = 0.0
            for m in members:
                d = self._point_distance_m(m, rep)
                if d > max_member_dist_m:
                    max_member_dist_m = d
            report["merged_groups_detail"].append({
                "representative": [float(rep[0]), float(rep[1])],
                "members": [[float(m[0]), float(m[1])] for m in members],
                "max_member_dist_m": float(max_member_dist_m)
            })

        gdf_new = gdf.copy()
        updated_row_count = 0
        drop_rows = []

        for ridx, geom in gdf_new.geometry.items():
            if not isinstance(geom, LineString):
                continue
            coords = list(geom.coords)
            if len(coords) < 2:
                continue

            changed = False
            s = coords[0]
            e = coords[-1]
            ns = endpoint_remap.get(s, s)
            ne = endpoint_remap.get(e, e)
            if ns != s:
                coords[0] = ns
                changed = True
            if ne != e:
                coords[-1] = ne
                changed = True

            if not changed:
                continue

            # remove consecutive duplicate coordinates after endpoint remap
            compact = [coords[0]]
            for c in coords[1:]:
                if c != compact[-1]:
                    compact.append(c)

            if len(compact) < 2:
                drop_rows.append(ridx)
                continue

            gdf_new.at[ridx, "geometry"] = LineString(compact)
            updated_row_count += 1

        if drop_rows:
            gdf_new = gdf_new.drop(index=drop_rows)

        if updated_row_count > 0 or len(drop_rows) > 0:
            self.env.vector_map = gdf_new.reset_index(drop=True)
            self.env.road_graph = self.env._build_topology_graph(self.env.vector_map)

        report["merged_group_count"] = len(merge_groups)
        report["merged_endpoint_count"] = merged_endpoint_count
        report["updated_row_count"] = updated_row_count
        report["dropped_row_count"] = len(drop_rows)
        return report

    def _ring_area_m2(self, ring_coords):
        """
        Compute polygon area (m^2) from lon/lat ring coords using local equirectangular projection.
        ring_coords can be nodes [(lon, lat), ...] with or without closure.
        """
        if not ring_coords:
            return 0.0
        pts = [tuple(p) for p in ring_coords]
        if len(pts) < 3:
            return 0.0
        if pts[0] != pts[-1]:
            pts = pts + [pts[0]]
        if len(pts) < 4:
            return 0.0

        lon0 = sum(p[0] for p in pts[:-1]) / max(1, (len(pts) - 1))
        lat0 = sum(p[1] for p in pts[:-1]) / max(1, (len(pts) - 1))
        r = 6378137.0
        xy = []
        for lon, lat in pts:
            x = math.radians(lon - lon0) * r * math.cos(math.radians(lat0))
            y = math.radians(lat - lat0) * r
            xy.append((x, y))

        area2 = 0.0
        for i in range(len(xy) - 1):
            x1, y1 = xy[i]
            x2, y2 = xy[i + 1]
            area2 += x1 * y2 - x2 * y1
        return abs(area2) * 0.5

    def _max_segment_length_m(self, coords):
        if coords is None or len(coords) < 2:
            return 0.0
        max_len = 0.0
        for i in range(len(coords) - 1):
            d = self._point_distance_m(coords[i], coords[i + 1])
            if d > max_len:
                max_len = d
        return max_len

    def _simplify_micro_zigzag_coords(self, coords, micro_edge_len_m):
        if coords is None:
            return [], 0
        pts = [tuple(p) for p in coords]
        if len(pts) < 3:
            return pts, 0

        removed = 0
        changed = True
        while changed and len(pts) >= 3:
            changed = False
            for i in range(1, len(pts) - 1):
                p0, p1, p2 = pts[i - 1], pts[i], pts[i + 1]
                l1 = self._point_distance_m(p0, p1)
                l2 = self._point_distance_m(p1, p2)
                chord = self._point_distance_m(p0, p2)

                # Short-short zigzag in tiny neighborhood
                cond_short_pair = (l1 <= micro_edge_len_m and l2 <= micro_edge_len_m and chord <= 2.2 * micro_edge_len_m)
                # One very short noisy kink
                cond_short_kink = (min(l1, l2) <= 0.65 * micro_edge_len_m and chord <= 1.6 * micro_edge_len_m)

                if cond_short_pair or cond_short_kink:
                    pts.pop(i)
                    removed += 1
                    changed = True
                    break

        return pts, removed

    def _point_distance_m(self, p1, p2):
        lat_ref = math.radians((p1[1] + p2[1]) * 0.5)
        dx = (p2[0] - p1[0]) * 111320.0 * math.cos(lat_ref)
        dy = (p2[1] - p1[1]) * 111320.0
        return math.sqrt(dx * dx + dy * dy)

    def _dedupe_similar_selected_candidates(self, selected_ids, valid_candidate, base_node=None):
        """
        Keep one representative when multiple chosen candidates are near-duplicate
        branches from the same base node.
        """
        if not isinstance(selected_ids, list) or len(selected_ids) <= 1:
            return selected_ids

        by_id = {}
        for cand in valid_candidate or []:
            try:
                by_id[int(cand.get("id"))] = cand
            except Exception:
                continue

        chosen = []
        for cid in selected_ids:
            try:
                cid_int = int(cid)
            except Exception:
                continue
            if cid_int in by_id:
                chosen.append(by_id[cid_int])
        if len(chosen) <= 1:
            return selected_ids

        def _safe_float(value, default=999.0):
            try:
                return float(value)
            except Exception:
                return float(default)

        def _score(cand):
            rep = cand.get("report", {}) or {}
            eff = _safe_float(rep.get("flow_support_ratio_effective_value", 0.0), 0.0)
            verified = _safe_float(rep.get("flow_support_verified_ratio", 0.0), 0.0)
            coverage = _safe_float(rep.get("flow_support_coverage_ratio", 0.0), 0.0)
            turn_val = _safe_float(rep.get("turn_angle_value", 999.0), 999.0)
            flow_dev = _safe_float(rep.get("flow_deviation_value", 999.0), 999.0)
            dist_val = _safe_float(cand.get("distance_m", 999.0), 999.0)
            return (
                -eff,
                -verified,
                -coverage,
                turn_val,
                flow_dev,
                dist_val,
                int(cand.get("id", 999999)),
            )

        def _trajectory_representative_score(cand):
            rep = cand.get("report", {}) or {}
            verdict = str(rep.get("trajectory_support_verdict", "")).strip().upper()
            verdict_rank = {"STRONG": 0, "PARTIAL": 1, "WEAK": 2}.get(verdict, 3)
            flow_dev = _safe_float(rep.get("flow_deviation_value", 999.0), 999.0)
            turn_val = _safe_float(rep.get("turn_angle_value", 999.0), 999.0)
            dist_val = _safe_float(cand.get("distance_m", 999.0), 999.0)
            coverage = _safe_float(rep.get("flow_support_coverage_ratio", 0.0), 0.0)
            verified = _safe_float(rep.get("flow_support_verified_ratio", 0.0), 0.0)
            eff = _safe_float(rep.get("flow_support_ratio_effective_value", 0.0), 0.0)
            return (
                verdict_rank,
                flow_dev,
                turn_val,
                dist_val,
                -coverage,
                -verified,
                -eff,
                int(cand.get("id", 999999)),
            )

        def _is_credible_trajectory_candidate(cand):
            rep = cand.get("report", {}) or {}
            verdict = str(rep.get("trajectory_support_verdict", "")).strip().upper()
            flow_dev = _safe_float(rep.get("flow_deviation_value", 999.0), 999.0)
            return verdict in {"STRONG", "PARTIAL"} and flow_dev <= 15.0

        def _support_overlap_ratio(a, b):
            ids_a = set(int(x) for x in (a.get("support_traj_ids") or []) if x is not None)
            ids_b = set(int(x) for x in (b.get("support_traj_ids") or []) if x is not None)
            if not ids_a or not ids_b:
                return 0.0
            return len(ids_a & ids_b) / float(max(1, min(len(ids_a), len(ids_b))))

        def _outgoing_bearing_diff_deg(a, b):
            if base_node is None:
                return 999.0
            a_pt = tuple(a.get("coordinates", []))
            b_pt = tuple(b.get("coordinates", []))
            if len(a_pt) < 2 or len(b_pt) < 2:
                return 999.0
            try:
                base = (float(base_node[0]), float(base_node[1]))
                cos_lat = max(abs(math.cos(math.radians(base[1]))), 1e-6)

                def _bearing(pt):
                    dx = (float(pt[0]) - base[0]) * cos_lat
                    dy = float(pt[1]) - base[1]
                    if abs(dx) < 1e-12 and abs(dy) < 1e-12:
                        return 0.0
                    return (math.degrees(math.atan2(dy, dx)) + 360.0) % 360.0

                return self._circular_angle_diff_deg(_bearing(a_pt), _bearing(b_pt))
            except Exception:
                return 999.0

        def _same_trajectory_representative(a, b, endpoint_dist_m):
            if not (_is_credible_trajectory_candidate(a) and _is_credible_trajectory_candidate(b)):
                return False
            a_rep = a.get("report", {}) or {}
            b_rep = b.get("report", {}) or {}
            flow_diff = abs(
                _safe_float(a_rep.get("flow_deviation_value", 999.0), 999.0)
                - _safe_float(b_rep.get("flow_deviation_value", 999.0), 999.0)
            )
            bearing_diff = _outgoing_bearing_diff_deg(a, b)
            overlap_ratio = _support_overlap_ratio(a, b)

            # Same dominant trajectory cluster: support IDs overlap heavily,
            # and the candidates leave the base in a similar direction.
            if overlap_ratio >= 0.60 and bearing_diff <= 25.0 and flow_diff <= 12.0:
                return True

            # Fallback for runs without support IDs: candidates may still be
            # alternative landings along the same outgoing corridor.
            if endpoint_dist_m <= 45.0 and bearing_diff <= 18.0 and flow_diff <= 8.0:
                return True

            return False

        kept = list(chosen)
        stable = False
        while not stable and len(kept) > 1:
            stable = True
            for i in range(len(kept) - 1):
                a = kept[i]
                a_pt = tuple(a.get("coordinates", []))
                a_rep = a.get("report", {}) or {}
                a_turn = _safe_float(a_rep.get("turn_angle_value", 999.0), 999.0)
                a_flow = _safe_float(a_rep.get("flow_deviation_value", 999.0), 999.0)
                for j in range(i + 1, len(kept)):
                    b = kept[j]
                    b_pt = tuple(b.get("coordinates", []))
                    if len(a_pt) < 2 or len(b_pt) < 2:
                        continue
                    b_rep = b.get("report", {}) or {}
                    b_turn = _safe_float(b_rep.get("turn_angle_value", 999.0), 999.0)
                    b_flow = _safe_float(b_rep.get("flow_deviation_value", 999.0), 999.0)
                    endpoint_dist_m = self._point_distance_m(a_pt, b_pt)
                    close = endpoint_dist_m <= 15.0
                    similar_turn = abs(a_turn - b_turn) <= 20.0
                    similar_flow = abs(a_flow - b_flow) <= 12.0
                    same_traj_rep = _same_trajectory_representative(a, b, endpoint_dist_m)
                    if not ((close and (similar_turn or similar_flow)) or same_traj_rep):
                        continue

                    if same_traj_rep:
                        remove_idx = (
                            j
                            if _trajectory_representative_score(a) <= _trajectory_representative_score(b)
                            else i
                        )
                    else:
                        remove_idx = j if _score(a) <= _score(b) else i
                    kept.pop(remove_idx)
                    stable = False
                    break
                if not stable:
                    break

        return [int(c.get("id")) for c in kept]

    def _resolve_candidate_graph_node(self, road_graph, pt, max_snap_m=0.5):
        if road_graph is None or pt is None or len(pt) < 2:
            return None
        pt = (float(pt[0]), float(pt[1]))
        if pt in road_graph.nodes():
            return pt

        best_node = None
        best_dist = float("inf")
        for node in road_graph.nodes():
            try:
                dist = self._point_distance_m(pt, node)
            except Exception:
                continue
            if dist < best_dist:
                best_node = node
                best_dist = dist
        if best_node is not None and best_dist <= float(max_snap_m):
            return best_node
        return None

    def _candidate_corridor_path_distance_m(self, road_graph, node_a, node_b):
        try:
            path = nx.shortest_path(road_graph, node_a, node_b, weight="length")
        except Exception:
            return None, None
        if len(path) < 2:
            return path, 0.0

        path_len = 0.0
        for u, v in zip(path[:-1], path[1:]):
            data = road_graph.get_edge_data(u, v) or {}
            try:
                path_len += float(data.get("length", self._point_distance_m(u, v)))
            except Exception:
                path_len += self._point_distance_m(u, v)
        return path, path_len

    def _same_outgoing_candidate_side(
            self,
            base_node,
            cand_a,
            cand_b,
            max_angle_diff_deg=35.0,
    ):
        if base_node is None:
            return False
        try:
            base = (float(base_node[0]), float(base_node[1]))
            pt_a = cand_a.get("coordinates", [])
            pt_b = cand_b.get("coordinates", [])
            pt_a = (float(pt_a[0]), float(pt_a[1]))
            pt_b = (float(pt_b[0]), float(pt_b[1]))
            ax, ay = self._lonlat_to_local_xy_m(pt_a, base)
            bx, by = self._lonlat_to_local_xy_m(pt_b, base)
            norm_a = math.sqrt(ax * ax + ay * ay)
            norm_b = math.sqrt(bx * bx + by * by)
            if norm_a < 1e-6 or norm_b < 1e-6:
                return False
            cos_val = max(-1.0, min(1.0, (ax * bx + ay * by) / (norm_a * norm_b)))
            angle_diff = math.degrees(math.acos(cos_val))
            return angle_diff <= float(max_angle_diff_deg)
        except Exception:
            return False

    def _same_linear_corridor_candidate(
            self,
            road_graph,
            cand_a,
            cand_b,
            max_path_m,
            base_node=None,
            long_max_path_m=None,
            long_min_distance_gap_m=20.0,
            long_min_distance_ratio=1.35,
            same_side_angle_deg=35.0,
    ):
        node_a = self._resolve_candidate_graph_node(road_graph, cand_a.get("coordinates", []))
        node_b = self._resolve_candidate_graph_node(road_graph, cand_b.get("coordinates", []))
        if node_a is None or node_b is None or node_a == node_b:
            return node_a is not None and node_a == node_b

        path, path_len = self._candidate_corridor_path_distance_m(road_graph, node_a, node_b)
        if path is None or path_len is None:
            return False

        for internal_node in path[1:-1]:
            try:
                if int(road_graph.degree(internal_node)) >= 3:
                    return False
            except Exception:
                return False

        if path_len <= float(max_path_m):
            return True

        if long_max_path_m is None or path_len > float(long_max_path_m):
            return False

        try:
            dist_a = float(cand_a.get("distance_m", 999999.0))
            dist_b = float(cand_b.get("distance_m", 999999.0))
        except Exception:
            return False

        near_dist = min(dist_a, dist_b)
        far_dist = max(dist_a, dist_b)
        if far_dist - near_dist < float(long_min_distance_gap_m):
            return False
        if near_dist <= 1e-6 or far_dist / near_dist < float(long_min_distance_ratio):
            return False

        return self._same_outgoing_candidate_side(
            base_node,
            cand_a,
            cand_b,
            max_angle_diff_deg=same_side_angle_deg,
        )

    def _dedupe_linear_corridor_candidates(self, valid_candidate, road_graph, max_path_m=None, base_node=None):
        """
        Dense-node shp files often split one real road corridor into many short
        edges. For one base node, candidates landing on nearby linearly connected
        target nodes should compete with each other even when they are not on the
        exact same edge. Keep the nearest candidate to the base.
        """
        if not isinstance(valid_candidate, list) or len(valid_candidate) <= 1:
            return valid_candidate

        if max_path_m is None:
            try:
                cfg = read_config()
                max_path_m = float(cfg.get("CANDIDATE_CORRIDOR_DEDUP_PATH_M", 30.0))
            except Exception:
                max_path_m = 30.0
        max_path_m = float(max_path_m)
        if max_path_m <= 0:
            return valid_candidate
        try:
            cfg = read_config()
            long_max_path_m = float(cfg.get("CANDIDATE_CORRIDOR_DEDUP_LONG_PATH_M", 90.0))
            long_min_distance_gap_m = float(cfg.get("CANDIDATE_CORRIDOR_DEDUP_LONG_MIN_GAP_M", 20.0))
            long_min_distance_ratio = float(cfg.get("CANDIDATE_CORRIDOR_DEDUP_LONG_MIN_RATIO", 1.35))
            same_side_angle_deg = float(cfg.get("CANDIDATE_CORRIDOR_DEDUP_SAME_SIDE_ANGLE_DEG", 35.0))
        except Exception:
            long_max_path_m = 90.0
            long_min_distance_gap_m = 20.0
            long_min_distance_ratio = 1.35
            same_side_angle_deg = 35.0

        ordered = sorted(
            valid_candidate,
            key=lambda c: (
                float(c.get("distance_m", 999999.0)),
                int(c.get("id", 999999)) if str(c.get("id", "")).isdigit() else 999999,
            )
        )
        kept = []
        removed = []
        for cand in ordered:
            duplicate_of = None
            for existing in kept:
                if self._same_linear_corridor_candidate(
                        road_graph,
                        cand,
                        existing,
                        max_path_m,
                        base_node=base_node,
                        long_max_path_m=long_max_path_m,
                        long_min_distance_gap_m=long_min_distance_gap_m,
                        long_min_distance_ratio=long_min_distance_ratio,
                        same_side_angle_deg=same_side_angle_deg,
                ):
                    duplicate_of = existing
                    break
            if duplicate_of is None:
                kept.append(cand)
            else:
                removed.append((cand, duplicate_of))

        if removed:
            print(
                "      [Candidate Dedup] Removed "
                f"{len(removed)} linear-corridor duplicate candidate(s); "
                f"path_threshold={max_path_m:.1f}m, "
                f"long_path_threshold={long_max_path_m:.1f}m, keep=nearest."
            )
            for cand, kept_cand in removed[:5]:
                c_pt = cand.get("coordinates", [])
                k_pt = kept_cand.get("coordinates", [])
                _log.debug(
                    "        -> dropped "
                    f"{float(c_pt[0]):.6f},{float(c_pt[1]):.6f}; kept "
                    f"{float(k_pt[0]):.6f},{float(k_pt[1]):.6f}"
                )

        return kept

    def _trajectory_support_verdict(self, support_profile, borrowed_risk, use_flow_numeric):
        if not use_flow_numeric:
            return "NOT_USED", "trajectory metrics are not used because reliability is NONE"

        coverage = float(support_profile.get("coverage_ratio_along_candidate", 0.0))
        verified = float(support_profile.get("verified_support_ratio", 0.0))
        nearby = int(support_profile.get("nearby_traj_count", 0) or 0)
        matched = int(support_profile.get("matched_flow_traj_count", 0) or 0)
        risk_reason = str(support_profile.get("risk_reason", "not_available"))
        borrowed_risk = str(borrowed_risk or "NOT_USED").upper()

        if borrowed_risk == "HIGH":
            return (
                "BORROWED_RISK",
                f"nearby trajectory support is likely borrowed or directionally mismatched; "
                f"coverage={coverage:.3f}, verified={verified:.3f}, reason={risk_reason}"
            )

        if nearby <= 0:
            return (
                "UNRELIABLE",
                "no nearby trajectory support was found along the candidate; trajectory evidence cannot support this link"
            )

        if borrowed_risk == "NOT_USED":
            if coverage < 0.15:
                return (
                    "WEAK",
                    f"coverage is only {coverage:.1%}; verified ratio is not meaningful because matched support "
                    f"covers too little of the candidate; borrowed risk was not evaluated due to sparse nearby support"
                )
            return (
                "WEAK",
                f"nearby support is too sparse to evaluate borrowed support reliably; "
                f"coverage={coverage:.3f}"
            )

        if coverage < 0.15:
            return (
                "WEAK",
                f"coverage is only {coverage:.1%}; verified ratio is not meaningful because matched support "
                f"covers too little of the candidate"
            )

        if borrowed_risk == "INSUFFICIENT" or matched < 3 or coverage < 0.35:
            return (
                "PARTIAL",
                f"trajectory support is partial or insufficient; coverage={coverage:.1%}, "
                f"verified={verified:.3f}, reason={risk_reason}"
            )

        if borrowed_risk == "LOW" and coverage >= 0.70 and verified >= 0.70:
            return (
                "STRONG",
                f"candidate has broad and directionally verified support; coverage={coverage:.1%}, "
                f"verified={verified:.3f}"
            )

        return (
            "PARTIAL",
            f"trajectory support is usable but not decisive; coverage={coverage:.1%}, "
            f"verified={verified:.3f}, borrowed_risk={borrowed_risk}"
        )

    def _linestring_length_m(self, geom):
        coords = list(geom.coords)
        if len(coords) < 2:
            return 0.0
        total = 0.0
        for i in range(len(coords) - 1):
            total += self._point_distance_m(coords[i], coords[i + 1])
        return total

    def _has_trajectory_near(self, base_node, search_span_deg=0.00016):
        if not hasattr(self, "traj_index"):
            return False
        search_bbox = (
            base_node[0] - search_span_deg,
            base_node[1] - search_span_deg,
            base_node[0] + search_span_deg,
            base_node[1] + search_span_deg
        )
        try:
            hit = next(self.traj_index.intersection(search_bbox), None)
            return hit is not None
        except Exception:
            return False

    def _get_trajectory_seed_thresholds(self):
        config = read_config()

        def _bool(name, default):
            raw = config.get(name, default)
            if isinstance(raw, bool):
                return raw
            return str(raw).strip().lower() in {"1", "true", "yes", "y", "on"}

        def _float(name, default):
            try:
                return float(config.get(name, default))
            except Exception:
                return float(default)

        def _int(name, default):
            try:
                return int(config.get(name, default))
            except Exception:
                return int(default)

        return {
            "enabled": _bool("ENABLE_TRAJECTORY_SEED_DISCOVERY", False),
            "min_distance_to_road_m": _float("TRAJ_SEED_MIN_DISTANCE_TO_ROAD_M", 35.0),
            "search_margin_m": _float("TRAJ_SEED_ROAD_SEARCH_MARGIN_M", 80.0),
            "target_length_m": _float("TRAJ_SEED_TARGET_LENGTH_M", 80.0),
            "min_length_m": _float("TRAJ_SEED_MIN_LENGTH_M", 35.0),
            "max_length_m": _float("TRAJ_SEED_MAX_LENGTH_M", 140.0),
            "grid_size_m": _float("TRAJ_SEED_GRID_SIZE_M", 25.0),
            "angle_bin_deg": _float("TRAJ_SEED_ANGLE_BIN_DEG", 15.0),
            "min_support_trajs": _int("TRAJ_SEED_MIN_SUPPORT_TRAJS", 3),
            "min_support_segments": _int("TRAJ_SEED_MIN_SUPPORT_SEGMENTS", 4),
            "max_trajectory_segments": _int("TRAJ_SEED_MAX_TRAJECTORY_SEGMENTS", 25000),
            "trajectory_stride": max(1, _int("TRAJ_SEED_TRAJECTORY_STRIDE", 1)),
            "window_stride_points": max(1, _int("TRAJ_SEED_WINDOW_STRIDE_POINTS", 3)),
            "dedup_distance_m": _float("TRAJ_SEED_DEDUP_DISTANCE_M", 25.0),
            "max_seeds": _int("TRAJ_SEED_MAX_SEEDS", 80),
            "simplify_tolerance_m": _float("TRAJ_SEED_SIMPLIFY_TOLERANCE_M", 2.0),
            "duplicate_distance_m": _float("TRAJ_SEED_DUPLICATE_DISTANCE_M", 12.0),
            "duplicate_angle_tolerance_deg": _float("TRAJ_SEED_DUPLICATE_ANGLE_TOLERANCE_DEG", 25.0),
            "duplicate_coverage_ratio": _float("TRAJ_SEED_DUPLICATE_COVERAGE_RATIO", 0.70),
            "coverage_sample_step_m": _float("TRAJ_SEED_COVERAGE_SAMPLE_STEP_M", 5.0),
        }

    def _line_to_local_m(self, line, origin):
        cos_lat = max(abs(math.cos(math.radians(float(origin[1])))), 1e-6)
        return LineString([
            self._lonlat_to_local_xy_m((float(x), float(y)), origin, cos_lat=cos_lat)
            for x, y in line.coords
        ])

    def _nearest_road_distance_to_line_m(self, line, road_graph=None, search_margin_m=80.0):
        road_graph = road_graph or self.get_road_graph()
        if road_graph is None or line is None or line.is_empty:
            return None

        centroid = line.centroid
        origin = (float(centroid.x), float(centroid.y))
        cos_lat = max(abs(math.cos(math.radians(origin[1]))), 1e-6)
        margin_lon = float(search_margin_m) / (111320.0 * cos_lat)
        margin_lat = float(search_margin_m) / 111320.0
        minx, miny, maxx, maxy = line.bounds
        query_mbr = MBR(
            miny - margin_lat,
            minx - margin_lon,
            maxy + margin_lat,
            maxx + margin_lon,
        )

        try:
            edge_keys = list(road_graph.range_query(query_mbr))
        except Exception:
            edge_keys = list(road_graph.edges())

        if not edge_keys:
            return float(search_margin_m)

        local_line = self._line_to_local_m(line, origin)
        best = None
        for u, v in edge_keys:
            try:
                data = road_graph.get_edge_data(u, v) or {}
                geom = data.get("geometry")
                edge_line = geom if geom is not None else LineString([tuple(u), tuple(v)])
                if edge_line is None or edge_line.is_empty:
                    continue
                local_edge = self._line_to_local_m(edge_line, origin)
                dist_m = float(local_line.distance(local_edge))
            except Exception:
                continue
            if best is None or dist_m < best:
                best = dist_m
        return float(search_margin_m) if best is None else float(best)

    def _local_linestring_angle_deg(self, line):
        coords = list(line.coords)
        if len(coords) < 2:
            return 0.0
        start = coords[0]
        end = coords[-1]
        dx = float(end[0]) - float(start[0])
        dy = float(end[1]) - float(start[1])
        if abs(dx) < 1e-9 and abs(dy) < 1e-9:
            return 0.0
        return (math.degrees(math.atan2(dy, dx)) + 360.0) % 180.0

    def _local_tangent_angle_deg(self, local_line, distance_m, window_m=4.0):
        length = float(local_line.length)
        if length <= 0.0:
            return 0.0
        half = max(float(window_m) * 0.5, 0.5)
        d0 = max(0.0, float(distance_m) - half)
        d1 = min(length, float(distance_m) + half)
        if d1 <= d0:
            d0 = max(0.0, float(distance_m) - 0.5)
            d1 = min(length, float(distance_m) + 0.5)
        if d1 <= d0:
            return self._local_linestring_angle_deg(local_line)
        p0 = local_line.interpolate(d0)
        p1 = local_line.interpolate(d1)
        dx = float(p1.x) - float(p0.x)
        dy = float(p1.y) - float(p0.y)
        if abs(dx) < 1e-9 and abs(dy) < 1e-9:
            return self._local_linestring_angle_deg(local_line)
        return (math.degrees(math.atan2(dy, dx)) + 360.0) % 180.0

    def _trajectory_seed_existing_coverage_profile(
            self,
            line,
            road_graph=None,
            search_margin_m=80.0,
            duplicate_distance_m=12.0,
            duplicate_angle_tolerance_deg=25.0,
            coverage_sample_step_m=5.0,
    ):
        road_graph = road_graph or self.get_road_graph()
        if road_graph is None or line is None or line.is_empty:
            return {
                "min_distance_m": None,
                "compatible_min_distance_m": None,
                "coverage_ratio": 0.0,
                "covered_sample_count": 0,
                "sample_count": 0,
            }

        centroid = line.centroid
        origin = (float(centroid.x), float(centroid.y))
        cos_lat = max(abs(math.cos(math.radians(origin[1]))), 1e-6)
        margin_lon = float(search_margin_m) / (111320.0 * cos_lat)
        margin_lat = float(search_margin_m) / 111320.0
        minx, miny, maxx, maxy = line.bounds
        query_mbr = MBR(
            miny - margin_lat,
            minx - margin_lon,
            maxy + margin_lat,
            maxx + margin_lon,
        )

        try:
            edge_keys = list(road_graph.range_query(query_mbr))
        except Exception:
            edge_keys = list(road_graph.edges())

        if not edge_keys:
            return {
                "min_distance_m": float(search_margin_m),
                "compatible_min_distance_m": None,
                "coverage_ratio": 0.0,
                "covered_sample_count": 0,
                "sample_count": 0,
            }

        local_line = self._line_to_local_m(line, origin)
        line_len = float(local_line.length)
        if line_len <= 0.0:
            return {
                "min_distance_m": 0.0,
                "compatible_min_distance_m": None,
                "coverage_ratio": 0.0,
                "covered_sample_count": 0,
                "sample_count": 0,
            }

        min_distance = None
        candidate_edges = []
        duplicate_distance = max(float(duplicate_distance_m), 0.1)
        sample_step = max(float(coverage_sample_step_m), 1.0)
        angle_tol = max(float(duplicate_angle_tolerance_deg), 0.0)
        edge_prefilter_m = duplicate_distance + sample_step

        for u, v in edge_keys:
            try:
                data = road_graph.get_edge_data(u, v) or {}
                geom = data.get("geometry")
                edge_line = geom if geom is not None else LineString([tuple(u), tuple(v)])
                if edge_line is None or edge_line.is_empty:
                    continue
                local_edge = self._line_to_local_m(edge_line, origin)
                dist_m = float(local_line.distance(local_edge))
            except Exception:
                continue

            if min_distance is None or dist_m < min_distance:
                min_distance = dist_m
            if dist_m <= edge_prefilter_m:
                candidate_edges.append({
                    "geometry": local_edge,
                    "angle_deg": self._local_linestring_angle_deg(local_edge),
                })

        if min_distance is None:
            min_distance = float(search_margin_m)

        sample_distances = []
        d = 0.0
        while d < line_len:
            sample_distances.append(d)
            d += sample_step
        if not sample_distances or sample_distances[-1] < line_len:
            sample_distances.append(line_len)

        covered = 0
        compatible_min_distance = None
        for sample_d in sample_distances:
            sample_pt = local_line.interpolate(float(sample_d))
            sample_angle = self._local_tangent_angle_deg(
                local_line,
                float(sample_d),
                window_m=max(sample_step, 2.0),
            )
            sample_covered = False
            for edge in candidate_edges:
                angle_diff = self._axial_angle_diff_deg(sample_angle, edge["angle_deg"])
                if angle_diff > angle_tol:
                    continue
                try:
                    sample_edge_dist = float(sample_pt.distance(edge["geometry"]))
                except Exception:
                    continue
                if compatible_min_distance is None or sample_edge_dist < compatible_min_distance:
                    compatible_min_distance = sample_edge_dist
                if sample_edge_dist <= duplicate_distance:
                    sample_covered = True
                    break
            if sample_covered:
                covered += 1

        sample_count = len(sample_distances)
        coverage_ratio = float(covered) / float(max(sample_count, 1))
        return {
            "min_distance_m": float(min_distance),
            "compatible_min_distance_m": (
                None if compatible_min_distance is None else float(compatible_min_distance)
            ),
            "coverage_ratio": float(coverage_ratio),
            "covered_sample_count": int(covered),
            "sample_count": int(sample_count),
        }

    def _segment_angle_deg(self, line):
        coords = list(line.coords)
        if len(coords) < 2:
            return 0.0
        start = coords[0]
        end = coords[-1]
        cos_lat = max(abs(math.cos(math.radians((start[1] + end[1]) * 0.5))), 1e-6)
        dx = (end[0] - start[0]) * cos_lat
        dy = end[1] - start[1]
        if abs(dx) < 1e-12 and abs(dy) < 1e-12:
            return 0.0
        return (math.degrees(math.atan2(dy, dx)) + 360.0) % 180.0

    def _trajectory_windows_for_seed_discovery(self, traj, target_length_m, min_length_m, max_length_m, stride_points):
        coords = [(float(x), float(y)) for x, y in list(traj.coords)]
        if len(coords) < 2:
            return

        n = len(coords)
        for start_idx in range(0, n - 1, int(stride_points)):
            total = 0.0
            end_idx = start_idx
            while end_idx + 1 < n and total < float(target_length_m):
                step_len = self._point_distance_m(coords[end_idx], coords[end_idx + 1])
                if step_len <= 0.0:
                    end_idx += 1
                    continue
                if total + step_len > float(max_length_m):
                    break
                total += step_len
                end_idx += 1
            if total < float(min_length_m) or end_idx <= start_idx:
                continue
            yield LineString(coords[start_idx:end_idx + 1]), total

    def discover_trajectory_seed_segments(self, force_enabled=False, output_dir=None):
        thresholds = self._get_trajectory_seed_thresholds()
        if not (bool(force_enabled) or thresholds["enabled"]):
            return {
                "status": "skipped",
                "reason": "ENABLE_TRAJECTORY_SEED_DISCOVERY=false",
                "records": [],
                "thresholds": thresholds,
            }
        if not is_traj_flow_enabled():
            return {
                "status": "skipped",
                "reason": "TRAJ_USAGE_MODE is not flow",
                "records": [],
                "thresholds": thresholds,
            }
        if not getattr(self, "trajectories", None):
            return {
                "status": "skipped",
                "reason": "no loaded trajectory segments",
                "records": [],
                "thresholds": thresholds,
            }

        road_graph = self.get_road_graph()
        grouped = {}
        considered = 0
        distance_rejected = 0
        duplicate_coverage_rejected = 0
        length_rejected = 0
        stride = int(thresholds["trajectory_stride"])
        max_windows = int(thresholds["max_trajectory_segments"])

        for traj_id, traj in enumerate(self.trajectories[::stride]):
            source_traj_id = traj_id * stride
            if considered >= max_windows:
                break
            if traj is None or traj.is_empty:
                continue
            for window_line, length_m in self._trajectory_windows_for_seed_discovery(
                    traj,
                    thresholds["target_length_m"],
                    thresholds["min_length_m"],
                    thresholds["max_length_m"],
                    thresholds["window_stride_points"],
            ):
                if considered >= max_windows:
                    break
                considered += 1
                if length_m < thresholds["min_length_m"] or length_m > thresholds["max_length_m"]:
                    length_rejected += 1
                    continue
                coverage_profile = self._trajectory_seed_existing_coverage_profile(
                    window_line,
                    road_graph=road_graph,
                    search_margin_m=max(
                        thresholds["search_margin_m"],
                        thresholds["min_distance_to_road_m"] + 10.0,
                    ),
                    duplicate_distance_m=thresholds["duplicate_distance_m"],
                    duplicate_angle_tolerance_deg=thresholds["duplicate_angle_tolerance_deg"],
                    coverage_sample_step_m=thresholds["coverage_sample_step_m"],
                )
                dist_m = coverage_profile.get("min_distance_m")
                if dist_m is None:
                    dist_m = thresholds["search_margin_m"]
                duplicate_coverage = float(coverage_profile.get("coverage_ratio", 0.0))
                if duplicate_coverage >= float(thresholds["duplicate_coverage_ratio"]):
                    duplicate_coverage_rejected += 1
                    continue

                centroid = window_line.centroid
                origin = (float(centroid.x), float(centroid.y))
                grid = max(float(thresholds["grid_size_m"]), 1.0)
                angle_bin = max(float(thresholds["angle_bin_deg"]), 1.0)
                x_m, y_m = self._lonlat_to_local_xy_m(origin, (0.0, 0.0), cos_lat=1.0)
                angle = self._segment_angle_deg(window_line)
                key = (
                    int(round(x_m / grid)),
                    int(round(y_m / grid)),
                    int(round(angle / angle_bin)),
                )
                group = grouped.setdefault(key, {
                    "segments": [],
                    "traj_ids": set(),
                })
                group["segments"].append({
                    "geometry": window_line,
                    "length_m": float(length_m),
                    "distance_to_road_m": float(dist_m),
                    "duplicate_coverage_ratio": float(duplicate_coverage),
                    "compatible_min_distance_m": coverage_profile.get("compatible_min_distance_m"),
                    "coverage_sample_count": int(coverage_profile.get("sample_count", 0)),
                    "covered_sample_count": int(coverage_profile.get("covered_sample_count", 0)),
                    "angle_deg": float(angle),
                    "source_traj_id": int(source_traj_id),
                })
                group["traj_ids"].add(int(source_traj_id))

        records = []
        for key, group in grouped.items():
            traj_ids = group["traj_ids"]
            segments = group["segments"]
            if len(traj_ids) < int(thresholds["min_support_trajs"]):
                continue
            if len(segments) < int(thresholds["min_support_segments"]):
                continue
            chosen = max(
                segments,
                key=lambda item: (
                    1.0 - float(item.get("duplicate_coverage_ratio", 0.0)),
                    item["distance_to_road_m"],
                    item["length_m"],
                )
            )
            geom = chosen["geometry"]
            if thresholds["simplify_tolerance_m"] > 0:
                centroid = geom.centroid
                origin = (float(centroid.x), float(centroid.y))
                local = self._line_to_local_m(geom, origin)
                simplified = local.simplify(float(thresholds["simplify_tolerance_m"]), preserve_topology=False)
                if simplified.geom_type == "LineString" and len(simplified.coords) >= 2:
                    cos_lat = max(abs(math.cos(math.radians(origin[1]))), 1e-6)
                    geom = LineString([
                        self._local_xy_m_to_lonlat(float(x), float(y), origin, cos_lat=cos_lat)
                        for x, y in simplified.coords
                    ])
            records.append({
                "seed_id": len(records),
                "geometry": geom,
                "start": [float(geom.coords[0][0]), float(geom.coords[0][1])],
                "end": [float(geom.coords[-1][0]), float(geom.coords[-1][1])],
                "length_m": float(self._linestring_length_m(geom)),
                "distance_to_road_m": float(chosen["distance_to_road_m"]),
                "duplicate_coverage_ratio": float(chosen.get("duplicate_coverage_ratio", 0.0)),
                "compatible_min_distance_m": chosen.get("compatible_min_distance_m"),
                "coverage_sample_count": int(chosen.get("coverage_sample_count", 0)),
                "covered_sample_count": int(chosen.get("covered_sample_count", 0)),
                "angle_deg": float(chosen["angle_deg"]),
                "support_traj_count": int(len(traj_ids)),
                "support_segment_count": int(len(segments)),
                "support_traj_ids": sorted(int(x) for x in list(traj_ids)[:200]),
            })

        records.sort(
            key=lambda item: (
                item["support_traj_count"],
                item["distance_to_road_m"],
                item["length_m"],
            ),
            reverse=True,
        )
        deduped = []
        for rec in records:
            mid = rec["geometry"].interpolate(0.5, normalized=True)
            keep = True
            for existing in deduped:
                other_mid = existing["geometry"].interpolate(0.5, normalized=True)
                mid_dist = self._point_distance_m((mid.x, mid.y), (other_mid.x, other_mid.y))
                angle_diff = self._axial_angle_diff_deg(rec["angle_deg"], existing["angle_deg"])
                if mid_dist <= thresholds["dedup_distance_m"] and angle_diff <= thresholds["angle_bin_deg"]:
                    keep = False
                    break
            if keep:
                rec["seed_id"] = len(deduped)
                deduped.append(rec)
            if len(deduped) >= int(thresholds["max_seeds"]):
                break

        result = {
            "status": "success",
            "records": deduped,
            "thresholds": thresholds,
            "summary": {
                "trajectory_count": int(len(self.trajectories)),
                "windows_considered": int(considered),
                "candidate_groups": int(len(grouped)),
                "selected_seed_count": int(len(deduped)),
                "distance_rejected": int(distance_rejected),
                "duplicate_coverage_rejected": int(duplicate_coverage_rejected),
                "length_rejected": int(length_rejected),
            }
        }

        if output_dir:
            self.save_trajectory_seed_outputs(result, output_dir=output_dir)
        return result

    def _seed_record_public_json(self, record):
        return {k: v for k, v in record.items() if k != "geometry"}

    def add_trajectory_seed_segments_to_graph(self, seed_records):
        if not seed_records or self.env.vector_map is None:
            return 0

        rows = []
        for rec in seed_records:
            geom = rec.get("geometry")
            if geom is None or geom.is_empty or geom.geom_type != "LineString":
                continue
            seed_id = int(rec.get("seed_id", len(rows)))
            rows.append({
                "geometry": geom,
                "type": "traj_seed",
                "id": "trajectory_seed",
                "seed_id": seed_id,
                "seed_dist_m": float(round(rec.get("distance_to_road_m", 0.0), 3)),
                "seed_sup": int(rec.get("support_traj_count", 0)),
            })

        if not rows:
            return 0

        start_idx = self._next_vector_map_index()
        new_index = list(range(start_idx, start_idx + len(rows)))
        seed_gdf = gpd.GeoDataFrame(rows, index=new_index, crs=self.env.vector_map.crs)
        self.env.vector_map = pd.concat([self.env.vector_map, seed_gdf], ignore_index=False)
        self.env.road_graph = self.env._build_topology_graph(self.env.vector_map)
        return len(rows)

    def save_trajectory_seed_outputs(self, seed_result, output_dir):
        os.makedirs(output_dir, exist_ok=True)
        records = seed_result.get("records", []) if isinstance(seed_result, dict) else []
        json_path = os.path.join(output_dir, "trajectory_seed_discovery_result.json")
        payload = dict(seed_result)
        payload["records"] = [self._seed_record_public_json(r) for r in records]
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)

        shp_path = None
        if records:
            seed_rows = []
            for rec in records:
                start = rec.get("start", [None, None])
                end = rec.get("end", [None, None])
                seed_rows.append({
                    "seed_id": int(rec.get("seed_id", len(seed_rows))),
                    "start_lon": float(start[0]),
                    "start_lat": float(start[1]),
                    "end_lon": float(end[0]),
                    "end_lat": float(end[1]),
                    "length_m": float(round(rec.get("length_m", 0.0), 3)),
                    "dist_road": float(round(rec.get("distance_to_road_m", 0.0), 3)),
                    "dup_cov": float(round(rec.get("duplicate_coverage_ratio", 0.0), 3)),
                    "cov_n": int(rec.get("covered_sample_count", 0)),
                    "samp_n": int(rec.get("coverage_sample_count", 0)),
                    "comp_dist": (
                        -1.0 if rec.get("compatible_min_distance_m") is None
                        else float(round(rec.get("compatible_min_distance_m", 0.0), 3))
                    ),
                    "angle_deg": float(round(rec.get("angle_deg", 0.0), 3)),
                    "sup_traj": int(rec.get("support_traj_count", 0)),
                    "sup_seg": int(rec.get("support_segment_count", 0)),
                    "geometry": rec["geometry"],
                })
            seed_gdf = gpd.GeoDataFrame(
                seed_rows,
                crs=self.env.vector_map.crs if self.env.vector_map is not None else "EPSG:4326",
            )
            shp_path = os.path.join(output_dir, "trajectory_seed_segments.shp")
            seed_gdf.to_file(shp_path, driver="ESRI Shapefile", encoding="utf-8")

        png_path = os.path.join(output_dir, "trajectory_seed_segments.png")
        self.visualize_trajectory_seed_segments(records, png_path)
        payload["output_paths"] = {"json": json_path, "shp": shp_path, "png": png_path}
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        return payload["output_paths"]

    def visualize_trajectory_seed_segments(self, seed_records, output_path):
        fig, ax = plt.subplots(figsize=(10, 10))
        if self.env.vector_map is not None and len(self.env.vector_map) > 0:
            base = self.env.vector_map.copy()
            if "type" in base.columns:
                base_non_seed = base[base["type"].astype(str) != "traj_seed"]
            else:
                base_non_seed = base
            if not base_non_seed.empty:
                base_non_seed.plot(ax=ax, color="#bdbdbd", linewidth=0.45, alpha=0.7, zorder=1)

        if getattr(self, "trajectories", None):
            for traj in self.trajectories[:1200]:
                try:
                    xs, ys = traj.xy
                    ax.plot(xs, ys, color="#7fcdbb", linewidth=0.25, alpha=0.12, zorder=2)
                except Exception:
                    continue

        if seed_records:
            seed_gdf = gpd.GeoDataFrame(
                [{"geometry": rec["geometry"]} for rec in seed_records],
                crs=self.env.vector_map.crs if self.env.vector_map is not None else "EPSG:4326",
            )
            seed_gdf.plot(ax=ax, color="#e31a1c", linewidth=2.2, alpha=0.95, zorder=4)
            starts = [rec["start"] for rec in seed_records]
            ends = [rec["end"] for rec in seed_records]
            ax.scatter([p[0] for p in starts], [p[1] for p in starts], s=18, color="#1f78b4", zorder=5, label="seed start")
            ax.scatter([p[0] for p in ends], [p[1] for p in ends], s=18, color="#ff7f00", zorder=5, label="seed end")

        config = read_config()
        rs_img = config.get("RS_IMG", {}) if isinstance(config.get("RS_IMG"), dict) else {}
        bound = rs_img.get("global_bound")
        if bound:
            try:
                min_lon, max_lon, min_lat, max_lat = [float(x) for x in str(bound).split(",")]
                ax.set_xlim(min_lon, max_lon)
                ax.set_ylim(min_lat, max_lat)
            except Exception:
                pass

        ax.set_aspect("equal", adjustable="box")
        ax.set_title(f"Trajectory-only seed discovery ({len(seed_records or [])} segments)")
        if seed_records:
            ax.legend(loc="upper right")
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        fig.savefig(output_path, dpi=220, bbox_inches="tight")
        plt.close(fig)
        return output_path

    def seed_trajectory_only_segments_before_base_node_search(self, output_dir=None, force_enabled=False):
        result = self.discover_trajectory_seed_segments(force_enabled=force_enabled, output_dir=output_dir)
        if result.get("status") != "success":
            return result
        inserted = self.add_trajectory_seed_segments_to_graph(result.get("records", []))
        result.setdefault("summary", {})["inserted_seed_count"] = int(inserted)
        if output_dir:
            self.save_trajectory_seed_outputs(result, output_dir=output_dir)
        return result

    @staticmethod
    def _circular_angle_diff_deg(a_deg, b_deg):
        diff = abs(float(a_deg) - float(b_deg)) % 360.0
        return min(diff, 360.0 - diff)

    def _degree2_straight_corridor_skip_reason(self, outgoing_bearings, straight_tol_deg=35.0):
        """
        Return a reason when a degree-2 node is just a through-corridor split.
        Uses directed bearings, so a true straight-through node has a gap near
        180 degrees. The axial fallback also suppresses duplicate same-side
        splits on the same corridor.
        """
        if not outgoing_bearings or len(outgoing_bearings) != 2:
            return None
        b0 = float(outgoing_bearings[0]) % 360.0
        b1 = float(outgoing_bearings[1]) % 360.0
        directed_diff = self._circular_angle_diff_deg(b0, b1)
        straight_gap = abs(180.0 - directed_diff)
        if straight_gap <= float(straight_tol_deg):
            return {
                "reason": "degree2_straight_through",
                "directed_angle_deg": float(directed_diff),
                "gap_to_180_deg": float(straight_gap),
            }

        axial_diff = self._axial_angle_diff_deg(b0 % 180.0, b1 % 180.0)
        if axial_diff <= float(straight_tol_deg):
            return {
                "reason": "degree2_same_corridor_axis",
                "directed_angle_deg": float(directed_diff),
                "axial_diff_deg": float(axial_diff),
            }
        return None

    @staticmethod
    def _bearing_deg(p0, p1):
        dx = float(p1[0]) - float(p0[0])
        dy = float(p1[1]) - float(p0[1])
        if abs(dx) < 1e-12 and abs(dy) < 1e-12:
            return 0.0
        return (float(math.degrees(math.atan2(dy, dx))) + 360.0) % 360.0

    def _merge_axial_angles_deg(self, angles_deg, tol_deg=20.0):
        merged = []
        for ang in angles_deg or []:
            ang = float(ang) % 180.0
            if all(self._axial_angle_diff_deg(ang, existing) > tol_deg for existing in merged):
                merged.append(ang)
        return merged

    def _incident_edge_angles_deg(self, node, road_graph=None):
        road_graph = road_graph or self.get_road_graph()
        if road_graph is None or node not in road_graph.nodes():
            return []

        angles = []
        p0 = (float(node[0]), float(node[1]))
        for nb in road_graph.neighbors(node):
            data = road_graph.get_edge_data(node, nb)
            if isinstance(data, dict) and 0 in data:
                data = data[0]

            line = None
            coords = (data or {}).get("coords")
            if coords and len(coords) >= 2:
                pts = []
                for c in coords:
                    if hasattr(c, "lng") and hasattr(c, "lat"):
                        pts.append((float(c.lng), float(c.lat)))
                    elif isinstance(c, (list, tuple)) and len(c) >= 2:
                        pts.append((float(c[0]), float(c[1])))
                if len(pts) >= 2:
                    line = pts
            if line is None:
                line = [p0, (float(nb[0]), float(nb[1]))]

            d_first = haversine_distance(line[0][0], line[0][1], p0[0], p0[1])
            d_last = haversine_distance(line[-1][0], line[-1][1], p0[0], p0[1])
            nxt = line[1] if d_first <= d_last else line[-2]
            dx = nxt[0] - p0[0]
            dy = nxt[1] - p0[1]
            if abs(dx) < 1e-12 and abs(dy) < 1e-12:
                continue
            angles.append((float(math.degrees(math.atan2(dy, dx))) + 360.0) % 180.0)
        return angles

    def _incident_edge_bearings_deg(self, node, road_graph=None):
        road_graph = road_graph or self.get_road_graph()
        if road_graph is None or node not in road_graph.nodes():
            return []

        bearings = []
        p0 = (float(node[0]), float(node[1]))
        for nb in road_graph.neighbors(node):
            data = road_graph.get_edge_data(node, nb)
            if isinstance(data, dict) and 0 in data:
                data = data[0]

            line = None
            coords = (data or {}).get("coords")
            if coords and len(coords) >= 2:
                pts = []
                for c in coords:
                    if hasattr(c, "lng") and hasattr(c, "lat"):
                        pts.append((float(c.lng), float(c.lat)))
                    elif isinstance(c, (list, tuple)) and len(c) >= 2:
                        pts.append((float(c[0]), float(c[1])))
                if len(pts) >= 2:
                    line = pts
            if line is None:
                line = [p0, (float(nb[0]), float(nb[1]))]

            d_first = haversine_distance(line[0][0], line[0][1], p0[0], p0[1])
            d_last = haversine_distance(line[-1][0], line[-1][1], p0[0], p0[1])
            nxt = line[1] if d_first <= d_last else line[-2]
            dx = nxt[0] - p0[0]
            dy = nxt[1] - p0[1]
            if abs(dx) < 1e-12 and abs(dy) < 1e-12:
                continue
            bearings.append((float(math.degrees(math.atan2(dy, dx))) + 360.0) % 360.0)
        return bearings

    def _axial_mean_angle_deg_weighted(self, angles_deg, weights=None):
        if not angles_deg:
            return None

        weighted_x = 0.0
        weighted_y = 0.0
        weights = list(weights or [])
        for idx, ang in enumerate(angles_deg):
            theta = math.radians(float(ang) % 180.0)
            weight = float(weights[idx]) if idx < len(weights) else 1.0
            if weight <= 0.0:
                continue
            weighted_x += weight * math.cos(2.0 * theta)
            weighted_y += weight * math.sin(2.0 * theta)

        if abs(weighted_x) < 1e-12 and abs(weighted_y) < 1e-12:
            return None
        return (math.degrees(0.5 * math.atan2(weighted_y, weighted_x)) + 180.0) % 180.0

    def _polyline_length_m(self, coords):
        if not coords or len(coords) < 2:
            return 0.0
        total = 0.0
        for p0, p1 in zip(coords[:-1], coords[1:]):
            total += haversine_distance(float(p0[0]), float(p0[1]), float(p1[0]), float(p1[1]))
        return float(total)

    def _incident_edge_bearing_lengths(self, node, road_graph=None):
        road_graph = road_graph or self.get_road_graph()
        if road_graph is None or node not in road_graph.nodes():
            return []

        samples = []
        p0 = (float(node[0]), float(node[1]))
        for nb in road_graph.neighbors(node):
            data = road_graph.get_edge_data(node, nb)
            if isinstance(data, dict) and 0 in data:
                data = data[0]

            line = None
            if isinstance(data, dict):
                line = data.get("coords") or data.get("geometry")
            if line is None:
                line = [node, nb]
            pts = []
            for p in list(line):
                if hasattr(p, "lng") and hasattr(p, "lat"):
                    pts.append((float(p.lng), float(p.lat)))
                elif isinstance(p, (list, tuple)) and len(p) >= 2:
                    pts.append((float(p[0]), float(p[1])))
            line = pts
            if len(line) < 2:
                continue

            d_first = haversine_distance(line[0][0], line[0][1], p0[0], p0[1])
            d_last = haversine_distance(line[-1][0], line[-1][1], p0[0], p0[1])
            nxt = line[1] if d_first <= d_last else line[-2]
            dx = nxt[0] - p0[0]
            dy = nxt[1] - p0[1]
            if abs(dx) < 1e-12 and abs(dy) < 1e-12:
                continue

            samples.append({
                "bearing": (float(math.degrees(math.atan2(dy, dx))) + 360.0) % 180.0,
                "length_m": self._polyline_length_m(line),
            })
        return samples

    def _stable_axis_from_bearing_lengths(
            self,
            bearing_lengths,
            min_axis_edge_len_m=12.0,
            min_samples_keep=1,
    ):
        if not bearing_lengths:
            return None, [], []

        filtered = [item for item in bearing_lengths if float(item.get("length_m", 0.0)) >= min_axis_edge_len_m]
        if len(filtered) < min_samples_keep:
            filtered = sorted(bearing_lengths, key=lambda item: float(item.get("length_m", 0.0)), reverse=True)
            filtered = filtered[:max(min_samples_keep, min(3, len(filtered)))]

        angles = [float(item["bearing"]) for item in filtered]
        weights = [max(float(item.get("length_m", 0.0)), 1.0) for item in filtered]
        axis_deg = self._axial_mean_angle_deg_weighted(angles, weights)
        return axis_deg, angles, weights

    def _near_miss_parallel_bridge_metrics(
            self,
            base_node,
            target_pt,
            road_graph,
            structure_bearings=None,
            structure_nodes=None,
            base_corridor_max_bend_deg=25.0,
            parallel_axis_max_diff_deg=22.0,
            min_axis_edge_len_m=12.0,
    ):
        road_graph = road_graph or self.get_road_graph()
        if road_graph is None:
            return None

        base_samples = self._incident_edge_bearing_lengths(base_node, road_graph=road_graph)
        if len(base_samples) < 2:
            return None

        base_angles = [float(item["bearing"]) for item in base_samples]
        corridor_bend_deg = self._axial_angle_diff_deg(base_angles[0], base_angles[1])
        if corridor_bend_deg > base_corridor_max_bend_deg:
            return None

        base_axis_deg, _, _ = self._stable_axis_from_bearing_lengths(
            base_samples,
            min_axis_edge_len_m=min_axis_edge_len_m,
            min_samples_keep=2,
        )
        if base_axis_deg is None:
            return None

        structure_samples = []
        for item in structure_bearings or []:
            if isinstance(item, dict):
                structure_samples.append({
                    "bearing": float(item.get("bearing", 0.0)),
                    "length_m": float(item.get("length_m", 0.0)),
                })

        if not structure_samples:
            for structure_node in structure_nodes or []:
                structure_samples.extend(self._incident_edge_bearing_lengths(tuple(structure_node), road_graph=road_graph))

        if not structure_samples and structure_bearings:
            structure_samples = [{"bearing": float(ang), "length_m": 1.0} for ang in structure_bearings]

        structure_axis_deg, structure_angles, structure_weights = self._stable_axis_from_bearing_lengths(
            structure_samples,
            min_axis_edge_len_m=min_axis_edge_len_m,
            min_samples_keep=1,
        )
        if structure_axis_deg is None:
            return None

        axis_gap_deg = self._axial_angle_diff_deg(base_axis_deg, structure_axis_deg)
        if axis_gap_deg > parallel_axis_max_diff_deg:
            return None

        return {
            "base_axis_deg": float(base_axis_deg),
            "structure_axis_deg": float(structure_axis_deg),
            "corridor_bend_deg": float(corridor_bend_deg),
            "axis_gap_deg": float(axis_gap_deg),
            "base_axis_samples": [float(x) for x in base_angles],
            "structure_axis_samples": [float(x) for x in structure_angles],
            "structure_axis_weights_m": [float(x) for x in structure_weights],
        }

    def get_dead_end_node_records(self):
        road_graph = self.get_road_graph()
        if road_graph is None:
            return []

        records = []
        for node, degree in road_graph.degree():
            if degree != 1:
                continue
            neighbors = list(road_graph.neighbors(node))
            neighbor = neighbors[0] if neighbors else None
            records.append({
                "node": [float(node[0]), float(node[1])],
                "type": "dead_end",
                "source_method": "get_base_nodes",
                "degree": int(degree),
                "neighbor": [float(neighbor[0]), float(neighbor[1])] if neighbor is not None else None,
                "trigger_reason": "degree_eq_1_dead_end",
            })
        return records

    def _select_near_miss_structure_representatives(
            self,
            base_node,
            comp_nodes,
            max_representatives=2,
            merge_dist_m=12.0,
            angle_merge_deg=20.0,
    ):
        if not comp_nodes:
            return []

        base_node = (float(base_node[0]), float(base_node[1]))
        ranked = sorted(
            comp_nodes,
            key=lambda cand: haversine_distance(
                base_node[0], base_node[1], float(cand[0]), float(cand[1])
            )
        )

        reps = []
        for cand in ranked:
            cand = (float(cand[0]), float(cand[1]))
            cand_bearing = self._bearing_deg(base_node, cand)
            keep = True
            for rep in reps:
                rep_dist = haversine_distance(cand[0], cand[1], rep[0], rep[1])
                rep_bearing = self._bearing_deg(base_node, rep)
                bearing_diff = self._circular_angle_diff_deg(cand_bearing, rep_bearing)
                if rep_dist < merge_dist_m or bearing_diff < angle_merge_deg:
                    keep = False
                    break
            if keep:
                reps.append(cand)
            if len(reps) >= max_representatives:
                break

        return reps or [(float(ranked[0][0]), float(ranked[0][1]))]

    def get_near_miss_endpoint_records(
            self,
            min_gap_m=8.0,
            max_gap_m=35.0,
            open_direction_clearance_deg=28.0,
            degree2_parallel_skip_deg=35.0,
            structure_cross_min_deg=45.0,
            structure_cross_max_deg=135.0,
            structure_align_max_deg=30.0,
            structure_angle_merge_deg=20.0,
            max_results=300,
    ):
        road_graph = self.get_road_graph()
        if road_graph is None:
            return []

        all_nodes = list(road_graph.nodes())
        if not all_nodes:
            return []

        try:
            from shapely.strtree import STRtree
            node_points = [Point(float(n[0]), float(n[1])) for n in all_nodes]
            tree = STRtree(node_points)
            node_id_map = {id(p): idx for idx, p in enumerate(node_points)}
        except Exception:
            tree = None
            node_id_map = {}

        query_span_deg = max_gap_m / 111320.0 * 1.5
        records = []
        seen = set()
        skipped_degree2_straight = 0

        for node, deg in road_graph.degree():
            if deg not in (2, 3):
                continue

            node_pt = Point(float(node[0]), float(node[1]))
            outgoing_bearings = self._incident_edge_bearings_deg(node, road_graph=road_graph)
            if len(outgoing_bearings) < 2:
                continue
            if deg == 2 and len(outgoing_bearings) == 2:
                straight_skip = self._degree2_straight_corridor_skip_reason(
                    outgoing_bearings,
                    straight_tol_deg=degree2_parallel_skip_deg,
                )
                if straight_skip is not None:
                    skipped_degree2_straight += 1
                    continue

            neighbor_set = set(road_graph.neighbors(node))
            neighbor_set.add(node)
            nearby_nodes = []

            if tree is not None:
                query_geom = node_pt.buffer(query_span_deg)
                queried = tree.query(query_geom)
                if hasattr(queried, "dtype"):
                    candidate_js = queried.tolist()
                else:
                    candidate_js = [node_id_map.get(id(g), -1) for g in queried]
                for j in candidate_js:
                    if j < 0:
                        continue
                    cand = all_nodes[j]
                    if cand in neighbor_set:
                        continue
                    gap_m = haversine_distance(float(node[0]), float(node[1]), float(cand[0]), float(cand[1]))
                    if min_gap_m <= gap_m <= max_gap_m:
                        nearby_nodes.append(cand)
            else:
                for cand in all_nodes:
                    if cand in neighbor_set:
                        continue
                    gap_m = haversine_distance(float(node[0]), float(node[1]), float(cand[0]), float(cand[1]))
                    if min_gap_m <= gap_m <= max_gap_m:
                        nearby_nodes.append(cand)

            if not nearby_nodes:
                continue

            local_subgraph = nx.Graph()
            local_subgraph.add_nodes_from(nearby_nodes)
            nearby_set = set(nearby_nodes)
            for u, v in road_graph.edges():
                if u in nearby_set and v in nearby_set:
                    local_subgraph.add_edge(u, v)
            if local_subgraph.number_of_nodes() == 0:
                continue

            matched_structures = []
            for comp_nodes in nx.connected_components(local_subgraph):
                comp_nodes = list(comp_nodes)
                if not comp_nodes:
                    continue

                anchor = min(
                    comp_nodes,
                    key=lambda cand: haversine_distance(float(node[0]), float(node[1]), float(cand[0]), float(cand[1]))
                )
                gap_to_anchor_m = haversine_distance(float(node[0]), float(node[1]), float(anchor[0]), float(anchor[1]))
                target_bearing = self._bearing_deg((float(node[0]), float(node[1])), (float(anchor[0]), float(anchor[1])))
                min_opening_diff = min(self._circular_angle_diff_deg(target_bearing, b) for b in outgoing_bearings)
                if min_opening_diff < open_direction_clearance_deg:
                    continue

                structure_bearings = []
                branchy = False
                for comp_node in comp_nodes:
                    structure_bearings.extend(self._incident_edge_bearings_deg(comp_node, road_graph=road_graph))
                    if road_graph.degree(comp_node) >= 3:
                        branchy = True

                unique_axials = self._merge_axial_angles_deg(structure_bearings, tol_deg=structure_angle_merge_deg)
                if len(unique_axials) >= 2:
                    branchy = True
                if not structure_bearings:
                    continue

                structure_diffs = [self._axial_angle_diff_deg(target_bearing, b) for b in structure_bearings]
                has_cross_attach = any(structure_cross_min_deg <= diff <= structure_cross_max_deg for diff in structure_diffs)
                has_branch_attach = branchy and min(structure_diffs) <= structure_align_max_deg
                if not (has_cross_attach or has_branch_attach):
                    continue

                parallel_bridge_metrics = self._near_miss_parallel_bridge_metrics(
                    node,
                    anchor,
                    road_graph,
                    structure_bearings=structure_bearings,
                    structure_nodes=comp_nodes,
                )
                if parallel_bridge_metrics is not None:
                    continue

                representatives = self._select_near_miss_structure_representatives(
                    node,
                    comp_nodes,
                    max_representatives=2,
                    merge_dist_m=12.0,
                    angle_merge_deg=20.0,
                )
                if not representatives:
                    continue

                matched_structures.append({
                    "anchor": anchor,
                    "representative_nodes": representatives,
                    "all_nodes": comp_nodes,
                    "gap_m": float(gap_to_anchor_m),
                    "target_bearing": float(target_bearing),
                    "trigger_reason": "branch_attach_to_local_structure" if has_branch_attach else "cross_attach_to_local_structure",
                    "open_direction_clearance_deg": float(min_opening_diff),
                    "branchy": bool(branchy),
                    "unique_axial_count": int(len(unique_axials)),
                    "structure_bearings": [float(x) for x in structure_bearings[:16]],
                })
                if len(matched_structures) >= 3:
                    break

            if not matched_structures:
                continue

            matched_structures.sort(key=lambda item: float(item.get("gap_m", 0.0)))
            target_structure_nodes = []
            target_keys = set()
            structure_infos = []
            for structure in matched_structures:
                reps = []
                for rep in structure["representative_nodes"]:
                    key = coords_to_key(rep)
                    if key in target_keys:
                        continue
                    target_keys.add(key)
                    rep_list = [float(rep[0]), float(rep[1])]
                    target_structure_nodes.append(rep_list)
                    reps.append(rep_list)
                structure_infos.append({
                    "anchor": [float(structure["anchor"][0]), float(structure["anchor"][1])],
                    "representative_nodes": reps,
                    "all_nodes": [[float(n[0]), float(n[1])] for n in structure["all_nodes"]],
                    "gap_m": float(structure["gap_m"]),
                    "target_bearing": float(structure["target_bearing"]),
                    "trigger_reason": structure["trigger_reason"],
                    "open_direction_clearance_deg": float(structure["open_direction_clearance_deg"]),
                    "node_count": int(len(structure["all_nodes"])),
                    "branchy": bool(structure["branchy"]),
                    "unique_axial_count": int(structure["unique_axial_count"]),
                    "structure_bearings": structure["structure_bearings"],
                })

            if not target_structure_nodes:
                continue

            primary = matched_structures[0]
            anchor = primary["anchor"]
            key = coords_to_key(node)
            if key not in seen:
                seen.add(key)
                records.append({
                    "node": [float(node[0]), float(node[1])],
                    "type": "near_miss_endpoint",
                    "source_method": "get_near_miss_endpoint_nodes",
                    "degree": int(deg),
                    "trigger_reason": primary["trigger_reason"],
                    "gap_m": float(primary["gap_m"]),
                    "target_bearing": float(primary["target_bearing"]),
                    "open_direction_clearance_deg": float(primary["open_direction_clearance_deg"]),
                    "anchor_target": [float(anchor[0]), float(anchor[1])],
                    "target_structure_nodes": target_structure_nodes,
                    "target_structures": structure_infos,
                    "structure_info": {
                        "node_count": int(sum(len(item["all_nodes"]) for item in matched_structures)),
                        "structure_count": int(len(matched_structures)),
                        "branchy": bool(any(item["branchy"] for item in matched_structures)),
                        "unique_axial_count": int(max(item["unique_axial_count"] for item in matched_structures)),
                        "structure_bearings": [
                            float(x)
                            for item in matched_structures
                            for x in item["structure_bearings"]
                        ][:16],
                    },
                    "parallel_bridge_filter": {
                        "applied": False,
                    },
                })
                if len(records) >= max_results:
                    if skipped_degree2_straight:
                        print(
                            "[NearMiss] Skipped "
                            f"{skipped_degree2_straight} degree-2 straight-corridor node(s) "
                            f"(angle near 180 or same corridor axis; tol={degree2_parallel_skip_deg:.1f} deg)."
                        )
                    return records

        if skipped_degree2_straight:
            print(
                "[NearMiss] Skipped "
                f"{skipped_degree2_straight} degree-2 straight-corridor node(s) "
                f"(angle near 180 or same corridor axis; tol={degree2_parallel_skip_deg:.1f} deg)."
            )
        return records

    def get_flow_break_records(
            self,
            angle_gap_deg=30.0,
            max_prefilter_nodes=180,
            max_flow_queries=60,
            min_turn_suspicion_deg=35.0,
            coarse_candidate_cap=600,
            max_analysis_samples=400,
            trajectory_span_deg=0.00016,
    ):
        road_graph = self.get_road_graph()
        if road_graph is None:
            return []

        suspicious = []
        for node, deg in road_graph.degree():
            if deg != 2:
                continue
            try:
                if not self._has_trajectory_near(node, search_span_deg=trajectory_span_deg):
                    continue
            except Exception:
                continue

            edge_angles = self._incident_edge_angles_deg(node, road_graph=road_graph)
            if len(edge_angles) < 2:
                continue
            bend_deg = self._axial_angle_diff_deg(edge_angles[0], edge_angles[1])
            if bend_deg < min_turn_suspicion_deg:
                continue
            suspicious.append({"node": node, "edge_angles": edge_angles, "bend_deg": bend_deg})

        if not suspicious:
            return []

        suspicious.sort(key=lambda item: item["bend_deg"], reverse=True)
        suspicious = suspicious[:max_prefilter_nodes]

        records = []
        seen = set()
        for item in suspicious[:max_flow_queries]:
            node = item["node"]
            try:
                flow_payload = self.get_dominant_flow_features(
                    node,
                    coarse_candidate_cap=coarse_candidate_cap,
                    max_analysis_samples=max_analysis_samples,
                    return_debug=True,
                )
            except Exception:
                continue
            if not isinstance(flow_payload, dict):
                continue

            flow_meta = flow_payload.get("flow_meta", {}) or {}
            if not flow_meta.get("allow_flow_virtual", False):
                continue

            flow_angles = []
            for flow in (flow_payload.get("dominant_flows") or [])[:2]:
                if "dominant_angle" in flow:
                    flow_angles.append(float(flow["dominant_angle"]))
            if not flow_angles:
                continue

            edge_angles = item["edge_angles"]
            best_gap = max(min(self._axial_angle_diff_deg(fa, ea) for ea in edge_angles) for fa in flow_angles)
            if best_gap <= angle_gap_deg:
                continue

            key = coords_to_key(node)
            if key in seen:
                continue
            seen.add(key)
            records.append({
                "node": [float(node[0]), float(node[1])],
                "type": "flow_break",
                "source_method": "get_flow_break_nodes",
                "degree": 2,
                "trigger_reason": "dominant_flow_deviates_from_incident_edges",
                "bend_deg": float(item["bend_deg"]),
                "incident_edge_angles": [float(x) for x in edge_angles],
                "dominant_flow_angles": [float(x) for x in flow_angles],
                "angle_gap_deg": float(best_gap),
                "flow_info": {
                    "flow_meta": flow_meta,
                    "top_confidence": float(flow_meta.get("top_confidence", 0.0)),
                    "top_flow_count": int(flow_meta.get("top_flow_count", 0)),
                },
            })
        return records

    def build_candidates_for_base_record(self, base_record, road_graph, link_generator):
        if not isinstance(base_record, dict):
            return []

        base_node_raw = base_record.get("node")
        if not base_node_raw or len(base_node_raw) < 2:
            return []
        base_node = (float(base_node_raw[0]), float(base_node_raw[1]))
        record_type = str(base_record.get("type", "dead_end"))

        if record_type == "trajectory_seed_point":
            return self._build_trajectory_seed_point_candidates(base_record, road_graph)

        if record_type == "trajectory_seed_line_endpoint":
            attachment_candidates = self._build_trajectory_seed_line_endpoint_candidates(base_record, road_graph)
            virtual_links = self.get_virtual_links_for_base_node(base_node, road_graph, link_generator)
            virtual_candidates = self.convert_virtual_links_to_candidates(base_node, virtual_links, road_graph)
            return self._merge_seed_attachment_candidates(attachment_candidates, virtual_candidates)

        if record_type == "dead_end":
            virtual_links = self.get_virtual_links_for_base_node(base_node, road_graph, link_generator)
            return self.convert_virtual_links_to_candidates(base_node, virtual_links, road_graph)

        if record_type == "near_miss_endpoint":
            candidates = []
            seen = set()
            structure_bearings = (
                ((base_record.get("structure_info") or {}).get("structure_bearings")) or []
            )

            def _append_candidate(target_pt, origin_label):
                if not target_pt or len(target_pt) < 2:
                    return
                cand_pt = (float(target_pt[0]), float(target_pt[1]))
                if cand_pt == base_node:
                    return
                parallel_bridge_metrics = self._near_miss_parallel_bridge_metrics(
                    base_node,
                    cand_pt,
                    road_graph,
                    structure_bearings=structure_bearings,
                )
                if parallel_bridge_metrics is not None:
                    return
                key = coords_to_key(cand_pt)
                if key in seen:
                    return
                seen.add(key)
                candidates.append({
                    "id": len(candidates),
                    "coordinates": [cand_pt[0], cand_pt[1]],
                    "distance_m": float(self._point_distance_m(base_node, cand_pt)),
                    "candidate_origin": "near_miss_geometry",
                    "virtual_link_info": {
                        "synthetic": False,
                        "target_type": "existing_node",
                        "origin": origin_label,
                        "base_record_type": record_type,
                        "target_structure": base_record.get("target_structure_nodes", []),
                    },
                    "reasoning": f"Near-miss structural candidate from {origin_label}; gap={float(base_record.get('gap_m', 0.0)):.1f}m."
                })

            _append_candidate(base_record.get("anchor_target"), "anchor_target")
            for target_pt in base_record.get("target_structure_nodes", [])[:8]:
                _append_candidate(target_pt, "target_structure")
            return candidates


        return []

    def _edge_payload_for_seed_attachment(self, road_graph, u, v):
        try:
            data = road_graph.get_edge_data(u, v)
        except Exception:
            return {}
        if isinstance(data, dict) and 0 in data and isinstance(data.get(0), dict):
            data = data[0]
        return data if isinstance(data, dict) else {}

    @staticmethod
    def _is_trajectory_seed_edge_payload(data):
        if not isinstance(data, dict):
            return False
        edge_type = str(data.get("type", "")).lower()
        edge_id = str(data.get("id", "")).lower()
        return "trajectory_seed_line" in edge_type or "trajectory_seed_line" in edge_id

    def _node_has_non_seed_incident_edge(self, road_graph, node):
        if road_graph is None or node not in road_graph.nodes():
            return False
        try:
            nbrs = list(road_graph.neighbors(node))
        except Exception:
            return False
        for nbr in nbrs:
            data = self._edge_payload_for_seed_attachment(road_graph, node, nbr)
            if not self._is_trajectory_seed_edge_payload(data):
                return True
        return False

    def _merge_seed_attachment_candidates(self, primary_candidates, fallback_candidates, dedup_m=3.0):
        merged = []
        for cand in list(primary_candidates or []) + list(fallback_candidates or []):
            pt = cand.get("coordinates") if isinstance(cand, dict) else None
            if not pt or len(pt) < 2:
                continue
            duplicate = False
            for kept in merged:
                try:
                    if self._point_distance_m(pt, kept["coordinates"]) <= float(dedup_m):
                        duplicate = True
                        break
                except Exception:
                    continue
            if duplicate:
                continue
            cand = dict(cand)
            cand["id"] = len(merged)
            merged.append(cand)
        return merged

    def _build_trajectory_seed_line_endpoint_candidates(self, base_record, road_graph):
        if road_graph is None:
            return []
        base_node_raw = base_record.get("node")
        if not base_node_raw or len(base_node_raw) < 2:
            return []
        base_node = (float(base_node_raw[0]), float(base_node_raw[1]))
        neighbor_raw = base_record.get("neighbor")
        neighbor = None
        if neighbor_raw and len(neighbor_raw) >= 2:
            neighbor = (float(neighbor_raw[0]), float(neighbor_raw[1]))

        radius_m = _config_float_value("TRAJ_SEED_LINE_ENDPOINT_CANDIDATE_RADIUS_M", 120.0)
        min_dist_m = _config_float_value("TRAJ_SEED_LINE_ENDPOINT_MIN_CANDIDATE_DIST_M", 1.0)
        projection_margin_m = _config_float_value("TRAJ_SEED_LINE_ENDPOINT_PROJECTION_MARGIN_M", 3.0)
        dedup_m = _config_float_value("TRAJ_SEED_LINE_ENDPOINT_DEDUP_M", 4.0)
        try:
            max_candidates = int(load_from_config("TRAJ_SEED_LINE_ENDPOINT_MAX_CANDIDATES", 12) or 12)
        except Exception:
            max_candidates = 12
        max_candidates = max(1, max_candidates)

        preferred_bearing = base_record.get("seed_outward_bearing")
        if preferred_bearing is None:
            preferred_bearing = base_record.get("target_bearing")
        if preferred_bearing is None and neighbor is not None:
            preferred_bearing = (self._bearing_deg(base_node, neighbor) + 180.0) % 360.0

        def _coords_from_edge(u, v):
            data = self._edge_payload_for_seed_attachment(road_graph, u, v)
            coords = data.get("coords") or data.get("geometry")
            pts = []
            if coords:
                for p in list(coords):
                    if hasattr(p, "lng") and hasattr(p, "lat"):
                        pts.append((float(p.lng), float(p.lat)))
                    elif isinstance(p, (list, tuple)) and len(p) >= 2:
                        pts.append((float(p[0]), float(p[1])))
            if len(pts) < 2:
                pts = [(float(u[0]), float(u[1])), (float(v[0]), float(v[1]))]
            return pts

        def _bearing_penalty(pt):
            if preferred_bearing is None:
                return 0.0
            try:
                return self._circular_angle_diff_deg(
                    float(preferred_bearing),
                    self._bearing_deg(base_node, pt),
                ) / 180.0
            except Exception:
                return 0.0

        scored = []
        excluded_nodes = {base_node}
        if neighbor is not None:
            excluded_nodes.add(neighbor)

        for node in road_graph.nodes():
            try:
                node_pt = (float(node[0]), float(node[1]))
            except Exception:
                continue
            if node_pt in excluded_nodes:
                continue
            if road_graph.has_edge(base_node, node_pt):
                continue
            if not self._node_has_non_seed_incident_edge(road_graph, node_pt):
                continue
            try:
                dist_m = self._point_distance_m(base_node, node_pt)
            except Exception:
                continue
            if not (float(min_dist_m) <= dist_m <= float(radius_m)):
                continue
            scored.append({
                "id": len(scored),
                "coordinates": [node_pt[0], node_pt[1]],
                "distance_m": float(dist_m),
                "candidate_origin": "trajectory_seed_line_nearest_node",
                "virtual_link_info": {
                    "synthetic": False,
                    "target_type": "existing_node",
                    "origin": "trajectory_seed_line_endpoint",
                    "base_record_type": "trajectory_seed_line_endpoint",
                    "seed_id": base_record.get("seed_id"),
                    "seed_endpoint_side": base_record.get("seed_endpoint_side"),
                },
                "reasoning": f"Nearby road node candidate for trajectory seed line endpoint; gap={dist_m:.1f}m.",
                "_sort_score": float(dist_m) + _bearing_penalty(node_pt) * 20.0,
            })

        for u, v in road_graph.edges():
            data = self._edge_payload_for_seed_attachment(road_graph, u, v)
            if self._is_trajectory_seed_edge_payload(data):
                continue
            coords = _coords_from_edge(u, v)
            for seg_idx, (p0, p1) in enumerate(zip(coords[:-1], coords[1:])):
                try:
                    cos_lat = max(abs(math.cos(math.radians(base_node[1]))), 1e-6)
                    p0_xy = self._lonlat_to_local_xy_m(p0, base_node, cos_lat=cos_lat)
                    p1_xy = self._lonlat_to_local_xy_m(p1, base_node, cos_lat=cos_lat)
                    seg_xy = LineString([p0_xy, p1_xy])
                    if seg_xy.is_empty or seg_xy.length <= projection_margin_m * 2.0:
                        continue
                    q_dist = float(seg_xy.project(Point(0.0, 0.0)))
                    if q_dist <= projection_margin_m or q_dist >= float(seg_xy.length) - projection_margin_m:
                        continue
                    q = seg_xy.interpolate(q_dist)
                    cand_pt = self._local_xy_m_to_lonlat(float(q.x), float(q.y), base_node, cos_lat=cos_lat)
                    dist_m = self._point_distance_m(base_node, cand_pt)
                except Exception:
                    continue
                if not (float(min_dist_m) <= dist_m <= float(radius_m)):
                    continue
                scored.append({
                    "id": len(scored),
                    "coordinates": [float(cand_pt[0]), float(cand_pt[1])],
                    "distance_m": float(dist_m),
                    "candidate_origin": "trajectory_seed_line_edge_projection",
                    "virtual_link_info": {
                        "synthetic": False,
                        "target_type": "edge_projection",
                        "origin": "trajectory_seed_line_endpoint",
                        "base_record_type": "trajectory_seed_line_endpoint",
                        "seed_id": base_record.get("seed_id"),
                        "seed_endpoint_side": base_record.get("seed_endpoint_side"),
                        "target_segment": [[float(p0[0]), float(p0[1])], [float(p1[0]), float(p1[1])]],
                        "split_edge_idx": int(seg_idx),
                        "split_edge_offset": float(q_dist / max(float(seg_xy.length), 1e-9)),
                    },
                    "reasoning": f"Nearby road-segment projection for trajectory seed line endpoint; gap={dist_m:.1f}m.",
                    "_sort_score": float(dist_m) + _bearing_penalty(cand_pt) * 20.0,
                })

        scored.sort(key=lambda c: (float(c.get("_sort_score", 9999.0)), float(c.get("distance_m", 9999.0))))
        candidates = []
        for cand in scored:
            pt = cand.get("coordinates")
            if not pt:
                continue
            duplicate = False
            for kept in candidates:
                if self._point_distance_m(pt, kept["coordinates"]) <= dedup_m:
                    duplicate = True
                    break
            if duplicate:
                continue
            cand = dict(cand)
            cand.pop("_sort_score", None)
            cand["id"] = len(candidates)
            candidates.append(cand)
            if len(candidates) >= max_candidates:
                break
        return candidates

    def _build_trajectory_seed_point_candidates(self, base_record, road_graph):
        if road_graph is None:
            return []
        base_node_raw = base_record.get("node")
        if not base_node_raw or len(base_node_raw) < 2:
            return []
        base_node = (float(base_node_raw[0]), float(base_node_raw[1]))

        radius_m = _config_float_value("TRAJ_SEED_POINT_CANDIDATE_RADIUS_M", 120.0)
        min_dist_m = _config_float_value("TRAJ_SEED_POINT_MIN_CANDIDATE_DIST_M", 6.0)
        projection_margin_m = _config_float_value("TRAJ_SEED_POINT_PROJECTION_MARGIN_M", 4.0)
        dedup_m = _config_float_value("TRAJ_SEED_POINT_DEDUP_M", 4.0)
        try:
            max_candidates = int(load_from_config("TRAJ_SEED_POINT_MAX_CANDIDATES", 10) or 10)
        except Exception:
            max_candidates = 10
        max_candidates = max(1, max_candidates)

        preferred_bearing = base_record.get("target_bearing")
        if preferred_bearing is None:
            dominant_angles = base_record.get("dominant_flow_angles") or []
            preferred_bearing = dominant_angles[0] if dominant_angles else None

        def _edge_data(u, v):
            try:
                data = road_graph.get_edge_data(u, v)
            except Exception:
                return {}
            if isinstance(data, dict) and 0 in data:
                data = data[0]
            return data if isinstance(data, dict) else {}

        def _coords_from_edge(u, v):
            data = _edge_data(u, v)
            coords = data.get("coords") or data.get("geometry")
            pts = []
            if coords:
                for p in list(coords):
                    if hasattr(p, "lng") and hasattr(p, "lat"):
                        pts.append((float(p.lng), float(p.lat)))
                    elif isinstance(p, (list, tuple)) and len(p) >= 2:
                        pts.append((float(p[0]), float(p[1])))
            if len(pts) < 2:
                pts = [(float(u[0]), float(u[1])), (float(v[0]), float(v[1]))]
            return pts

        scored = []
        for node in road_graph.nodes():
            try:
                node_pt = (float(node[0]), float(node[1]))
                dist_m = self._point_distance_m(base_node, node_pt)
            except Exception:
                continue
            if not (min_dist_m <= dist_m <= radius_m):
                continue
            bearing_penalty = 0.0
            if preferred_bearing is not None:
                bearing_penalty = self._circular_angle_diff_deg(
                    float(preferred_bearing),
                    self._bearing_deg(base_node, node_pt),
                ) / 180.0
            scored.append({
                "id": len(scored),
                "coordinates": [node_pt[0], node_pt[1]],
                "distance_m": float(dist_m),
                "candidate_origin": "trajectory_seed_nearest_node",
                "virtual_link_info": {
                    "synthetic": False,
                    "target_type": "existing_node",
                    "origin": "trajectory_seed_point",
                    "base_record_type": "trajectory_seed_point",
                    "seed_id": base_record.get("seed_id"),
                },
                "reasoning": f"Nearby road node candidate for trajectory seed point; gap={dist_m:.1f}m.",
                "_sort_score": float(dist_m) + float(bearing_penalty) * 20.0,
            })

        for u, v in road_graph.edges():
            coords = _coords_from_edge(u, v)
            for seg_idx, (p0, p1) in enumerate(zip(coords[:-1], coords[1:])):
                try:
                    cos_lat = max(abs(math.cos(math.radians(base_node[1]))), 1e-6)
                    p0_xy = self._lonlat_to_local_xy_m(p0, base_node, cos_lat=cos_lat)
                    p1_xy = self._lonlat_to_local_xy_m(p1, base_node, cos_lat=cos_lat)
                    seg_xy = LineString([p0_xy, p1_xy])
                    if seg_xy.is_empty or seg_xy.length <= projection_margin_m * 2.0:
                        continue
                    q_dist = float(seg_xy.project(Point(0.0, 0.0)))
                    if q_dist <= projection_margin_m or q_dist >= float(seg_xy.length) - projection_margin_m:
                        continue
                    q = seg_xy.interpolate(q_dist)
                    cand_pt = self._local_xy_m_to_lonlat(float(q.x), float(q.y), base_node, cos_lat=cos_lat)
                    dist_m = self._point_distance_m(base_node, cand_pt)
                except Exception:
                    continue
                if not (min_dist_m <= dist_m <= radius_m):
                    continue
                bearing_penalty = 0.0
                if preferred_bearing is not None:
                    bearing_penalty = self._circular_angle_diff_deg(
                        float(preferred_bearing),
                        self._bearing_deg(base_node, cand_pt),
                    ) / 180.0
                scored.append({
                    "id": len(scored),
                    "coordinates": [float(cand_pt[0]), float(cand_pt[1])],
                    "distance_m": float(dist_m),
                    "candidate_origin": "trajectory_seed_edge_projection",
                    "virtual_link_info": {
                        "synthetic": False,
                        "target_type": "edge_projection",
                        "origin": "trajectory_seed_point",
                        "base_record_type": "trajectory_seed_point",
                        "seed_id": base_record.get("seed_id"),
                        "target_segment": [[float(p0[0]), float(p0[1])], [float(p1[0]), float(p1[1])]],
                        "split_edge_idx": int(seg_idx),
                        "split_edge_offset": float(q_dist / max(float(seg_xy.length), 1e-9)),
                    },
                    "reasoning": f"Nearby road-segment projection for trajectory seed point; gap={dist_m:.1f}m.",
                    "_sort_score": float(dist_m) + float(bearing_penalty) * 20.0,
                })

        scored.sort(key=lambda c: (float(c.get("_sort_score", 9999.0)), float(c.get("distance_m", 9999.0))))
        candidates = []
        for cand in scored:
            pt = cand.get("coordinates")
            if not pt:
                continue
            duplicate = False
            for kept in candidates:
                if self._point_distance_m(pt, kept["coordinates"]) <= dedup_m:
                    duplicate = True
                    break
            if duplicate:
                continue
            cand = dict(cand)
            cand.pop("_sort_score", None)
            cand["id"] = len(candidates)
            candidates.append(cand)
            if len(candidates) >= max_candidates:
                break
        return candidates

    def _collect_t_junction_projection_corridors(
            self,
            road_graph,
            seed_edges,
            base_node,
            parent_node,
            max_length_m,
            max_edges,
    ):
        """
        Build short degree-2 road corridors around nearby seed edges for
        T-junction projection. This keeps the detector robust to dense node
        splitting while stopping before complex intersections.
        """
        excluded_nodes = {tuple(base_node), tuple(parent_node)}
        seen_corridors = set()
        corridors = []

        def _edge_key(a, b):
            return tuple(sorted((tuple(a), tuple(b))))

        def _edge_data(a, b):
            data = road_graph.get_edge_data(a, b)
            if isinstance(data, dict) and 0 in data:
                data = data[0]
            return data if isinstance(data, dict) else {}

        def _edge_len(a, b):
            data = _edge_data(a, b)
            try:
                return float(data.get("length", self._point_distance_m(a, b)))
            except Exception:
                return float(self._point_distance_m(a, b))

        def _extend(start, previous, edge_keys, nodes, current_len):
            cur = tuple(start)
            last = tuple(previous)
            while len(edge_keys) < int(max_edges) and current_len < float(max_length_m):
                try:
                    if int(road_graph.degree(cur)) != 2:
                        break
                except Exception:
                    break
                next_nodes = [tuple(n) for n in road_graph.neighbors(cur) if tuple(n) != last]
                if len(next_nodes) != 1:
                    break
                nxt = next_nodes[0]
                if nxt in excluded_nodes:
                    break
                key = _edge_key(cur, nxt)
                if key in edge_keys:
                    break
                next_len = _edge_len(cur, nxt)
                if current_len + next_len > float(max_length_m):
                    break
                edge_keys.append(key)
                nodes.append(nxt)
                current_len += next_len
                last, cur = cur, nxt
            return current_len

        for u_raw, v_raw in seed_edges:
            u = tuple(u_raw)
            v = tuple(v_raw)
            if u in excluded_nodes or v in excluded_nodes:
                continue
            seed_key = _edge_key(u, v)
            seed_len = _edge_len(u, v)
            if seed_len <= 0:
                continue

            left_nodes = [u]
            right_nodes = [v]
            edge_keys = [seed_key]
            total_len = seed_len
            total_len = _extend(u, v, edge_keys, left_nodes, total_len)
            total_len = _extend(v, u, edge_keys, right_nodes, total_len)
            ordered_nodes = list(reversed(left_nodes)) + right_nodes
            corridor_key = frozenset(edge_keys)
            if corridor_key in seen_corridors:
                continue
            seen_corridors.add(corridor_key)
            if len(ordered_nodes) < 2:
                continue
            corridors.append({
                "nodes": ordered_nodes,
                "edge_keys": list(edge_keys),
                "length_m": float(total_len),
                "seed_edge": [u, v],
                "seed_data": _edge_data(u, v),
            })

        return corridors

    def _detect_t_junction_projection_candidates(
            self,
            base_node,
            road_graph,
            existing_candidates=None,
            max_gap_m=None,
            min_gap_m=None,
            extension_angle_gate_deg=None,
            perpendicular_gate_deg=None,
            endpoint_margin_m=None,
            dedup_dist_m=None,
    ):
        """
        Detect high-confidence short T-junction landing gaps.

        This is intentionally geometry-only and conservative: the base node must
        be an endpoint, the projected landing must be inside a non-incident road
        segment, the short link must extend the current endpoint direction, and
        it must be close to perpendicular to the target road.
        """
        if road_graph is None or base_node not in road_graph.nodes():
            return []
        thresholds = self._get_t_junction_auto_thresholds()
        try:
            base_degree = int(road_graph.degree(base_node))
            if base_degree != 1:
                if bool(thresholds.get("debug", False)):
                    print(
                        "      [T-Junction Auto Debug] Skip: base node is not an endpoint "
                        f"(degree={base_degree})."
                    )
                return []
        except Exception:
            return []

        max_gap_m = float(max_gap_m if max_gap_m is not None else thresholds["max_gap_m"])
        min_gap_m = float(min_gap_m if min_gap_m is not None else thresholds["min_gap_m"])
        extension_angle_gate_deg = float(
            extension_angle_gate_deg
            if extension_angle_gate_deg is not None
            else thresholds["extension_angle_gate_deg"]
        )
        perpendicular_gate_deg = float(
            perpendicular_gate_deg
            if perpendicular_gate_deg is not None
            else thresholds["perpendicular_gate_deg"]
        )
        endpoint_margin_m = float(
            endpoint_margin_m
            if endpoint_margin_m is not None
            else thresholds["endpoint_margin_m"]
        )
        dedup_dist_m = float(
            dedup_dist_m
            if dedup_dist_m is not None
            else thresholds["dedup_dist_m"]
        )
        corridor_max_length_m = float(thresholds.get("corridor_max_length_m", 80.0))
        corridor_max_edges = int(thresholds.get("corridor_max_edges", 16))

        if max_gap_m <= 0:
            return []
        min_gap_m = max(0.0, min_gap_m)
        endpoint_margin_m = max(0.0, endpoint_margin_m)
        corridor_max_length_m = max(max_gap_m, corridor_max_length_m)
        corridor_max_edges = max(1, corridor_max_edges)

        base_node = (float(base_node[0]), float(base_node[1]))
        neighbors = list(road_graph.neighbors(base_node))
        if len(neighbors) != 1:
            if bool(thresholds.get("debug", False)):
                print(
                    "      [T-Junction Auto Debug] Skip: endpoint neighbor count changed "
                    f"(neighbors={len(neighbors)})."
                )
            return []
        parent = (float(neighbors[0][0]), float(neighbors[0][1]))
        cos_lat = max(abs(math.cos(math.radians(base_node[1]))), 1e-6)
        parent_xy = self._lonlat_to_local_xy_m(parent, base_node, cos_lat=cos_lat)
        incoming_vec = np.array([-parent_xy[0], -parent_xy[1]], dtype=float)  # parent -> base
        incoming_norm = float(np.linalg.norm(incoming_vec))
        if incoming_norm < 1.0:
            if bool(thresholds.get("debug", False)):
                print(
                    "      [T-Junction Auto Debug] Skip: incoming endpoint segment is too short "
                    f"({incoming_norm:.2f}m)."
                )
            return []
        incoming_unit = incoming_vec / incoming_norm

        lon_margin = max_gap_m / (111320.0 * cos_lat)
        lat_margin = max_gap_m / 111320.0
        query_mbr = MBR(
            base_node[1] - lat_margin,
            base_node[0] - lon_margin,
            base_node[1] + lat_margin,
            base_node[0] + lon_margin,
        )
        try:
            edge_keys = list(road_graph.range_query(query_mbr))
        except Exception:
            edge_keys = [(u, v) for u, v in road_graph.edges()]

        existing_candidates = existing_candidates or []
        existing_points = []
        for cand in existing_candidates:
            try:
                coord = cand.get("coordinates")
                existing_points.append((cand, (float(coord[0]), float(coord[1]))))
            except Exception:
                continue

        debug_enabled = bool(thresholds.get("debug", False))
        debug_stats = {
            "range_edges": 0,
            "unique_edges": 0,
            "corridors_checked": 0,
            "segments_checked": 0,
            "incident_edge": 0,
            "duplicate_edge": 0,
            "corridor_duplicate": 0,
            "short_segment": 0,
            "projection_outside_segment": 0,
            "endpoint_margin": 0,
            "gap_out_of_range": 0,
            "extension_angle": 0,
            "perpendicular_angle": 0,
            "detections": 0,
        }

        detections = []
        seen_edges = set()
        seed_edges = []
        debug_stats["range_edges"] = len(edge_keys)
        for u_raw, v_raw in edge_keys:
            u = tuple(u_raw)
            v = tuple(v_raw)
            if base_node in {u, v} or parent in {u, v}:
                debug_stats["incident_edge"] += 1
                continue
            edge_key = tuple(sorted((u, v)))
            if edge_key in seen_edges:
                debug_stats["duplicate_edge"] += 1
                continue
            seen_edges.add(edge_key)
            debug_stats["unique_edges"] += 1
            seed_edges.append((u, v))

        corridors = self._collect_t_junction_projection_corridors(
            road_graph=road_graph,
            seed_edges=seed_edges,
            base_node=base_node,
            parent_node=parent,
            max_length_m=corridor_max_length_m,
            max_edges=corridor_max_edges,
        )
        debug_stats["corridors_checked"] = len(corridors)
        seen_corridors = set()

        for corridor in corridors:
            corridor_key = frozenset(corridor.get("edge_keys", []))
            if corridor_key in seen_corridors:
                debug_stats["corridor_duplicate"] += 1
                continue
            seen_corridors.add(corridor_key)

            coords = [(float(pt[0]), float(pt[1])) for pt in corridor.get("nodes", [])]
            if len(coords) < 2:
                continue
            local_coords = [
                tuple(self._lonlat_to_local_xy_m(pt, base_node, cos_lat=cos_lat))
                for pt in coords
            ]
            corridor_line = LineString(local_coords)
            if corridor_line.is_empty or corridor_line.length < 2.0:
                debug_stats["short_segment"] += 1
                continue
            debug_stats["segments_checked"] += max(1, len(local_coords) - 1)

            q_dist = float(corridor_line.project(Point(0.0, 0.0)))
            if q_dist <= 0.0 or q_dist >= float(corridor_line.length):
                debug_stats["projection_outside_segment"] += 1
                continue
            if q_dist < endpoint_margin_m or q_dist > float(corridor_line.length) - endpoint_margin_m:
                debug_stats["endpoint_margin"] += 1
                continue

            q_geom = corridor_line.interpolate(q_dist)
            q_xy = np.array([float(q_geom.x), float(q_geom.y)], dtype=float)
            gap_m = float(np.linalg.norm(q_xy))
            if gap_m > max_gap_m:
                debug_stats["gap_out_of_range"] += 1
                continue
            # Keep the minimum gap as a noise guard, but do not let it force a
            # visibly skewed endpoint snap when the projection is a clean T.
            allow_short_gap_projection = False

            short_unit = q_xy / max(gap_m, 1e-9)
            extension_angle = float(math.degrees(math.acos(max(-1.0, min(1.0, np.dot(short_unit, incoming_unit))))))
            if extension_angle > extension_angle_gate_deg:
                debug_stats["extension_angle"] += 1
                continue

            cumulative = 0.0
            split_idx = 0
            split_offset = 0.0
            target_unit = None
            for idx in range(len(local_coords) - 1):
                p0_xy = np.array(local_coords[idx], dtype=float)
                p1_xy = np.array(local_coords[idx + 1], dtype=float)
                seg_vec = p1_xy - p0_xy
                seg_len = float(np.linalg.norm(seg_vec))
                if seg_len < 1e-9:
                    continue
                if cumulative + seg_len >= q_dist - 1e-6:
                    split_idx = idx
                    split_offset = (q_dist - cumulative) / max(seg_len, 1e-9)
                    target_unit = seg_vec / max(seg_len, 1e-9)
                    break
                cumulative += seg_len
            if target_unit is None:
                debug_stats["projection_outside_segment"] += 1
                continue

            target_angle = float(math.degrees(math.acos(max(-1.0, min(1.0, abs(np.dot(short_unit, target_unit)))))))
            perpendicular_error = abs(90.0 - target_angle)
            if perpendicular_error > perpendicular_gate_deg:
                debug_stats["perpendicular_angle"] += 1
                continue
            if gap_m < min_gap_m:
                allow_short_gap_projection = (
                    gap_m >= 0.5
                    and extension_angle <= min(10.0, extension_angle_gate_deg)
                    and perpendicular_error <= min(10.0, perpendicular_gate_deg)
                )
                if not allow_short_gap_projection:
                    debug_stats["gap_out_of_range"] += 1
                    continue

            q_lon = base_node[0] + q_xy[0] / (111320.0 * cos_lat)
            q_lat = base_node[1] + q_xy[1] / 111320.0
            q_pt = (float(q_lon), float(q_lat))
            matched_existing = None
            for cand, cand_pt in existing_points:
                if self._point_distance_m(q_pt, cand_pt) <= dedup_dist_m:
                    matched_existing = cand
                    break

            seed_edge = corridor.get("seed_edge") or [coords[0], coords[-1]]
            seed_data = corridor.get("seed_data") or {}
            info = {
                "synthetic": True,
                "target_type": "projected_road_landing",
                "origin": "auto_t_junction_projection",
                "target_segment": [[float(seed_edge[0][0]), float(seed_edge[0][1])], [float(seed_edge[1][0]), float(seed_edge[1][1])]],
                "target_corridor": [[float(pt[0]), float(pt[1])] for pt in coords],
                "target_corridor_edge_count": int(len(corridor.get("edge_keys", []))),
                "target_corridor_length_m": float(round(corridor.get("length_m", corridor_line.length), 3)),
                "split_edge_idx": int(split_idx),
                "split_edge_offset": float(round(split_offset, 6)),
                "gap_m": float(round(gap_m, 3)),
                "extension_angle_deg": float(round(extension_angle, 2)),
                "perpendicular_error_deg": float(round(perpendicular_error, 2)),
                "target_fid": seed_data.get("fid"),
                "matched_existing_candidate": bool(matched_existing is not None),
            }

            if matched_existing is not None:
                matched_existing["auto_accept"] = True
                matched_existing["candidate_origin_original"] = matched_existing.get("candidate_origin", "real")
                matched_existing["candidate_origin"] = "auto_t_junction_projection"
                matched_existing["visual_color"] = "green"
                matched_existing["virtual_link_info"] = info
                matched_existing["reasoning"] = (
                    "Auto T-junction projection: existing candidate matches the perpendicular landing point; "
                    f"gap={gap_m:.1f}m, extension_angle={extension_angle:.1f}deg, "
                    f"perpendicular_error={perpendicular_error:.1f}deg."
                )
                detections.append(matched_existing)
            else:
                detections.append({
                    "id": None,
                    "coordinates": [q_pt[0], q_pt[1]],
                    "distance_m": float(gap_m),
                    "candidate_origin": "auto_t_junction_projection",
                    "visual_color": "green",
                    "auto_accept": True,
                    "virtual_link_info": info,
                    "reasoning": (
                        "Auto T-junction projection: short perpendicular landing to nearby road corridor; "
                        f"gap={gap_m:.1f}m, extension_angle={extension_angle:.1f}deg, "
                        f"perpendicular_error={perpendicular_error:.1f}deg."
                    )
                })
            debug_stats["detections"] += 1

        if len(detections) > 1:
            unique_detections = []
            for cand in sorted(detections, key=lambda c: float(c.get("distance_m", 999999.0))):
                coord = cand.get("coordinates")
                if not coord or len(coord) < 2:
                    continue
                is_duplicate = False
                for kept in unique_detections:
                    kept_coord = kept.get("coordinates")
                    if kept_coord and self._point_distance_m(coord, kept_coord) <= max(dedup_dist_m, 2.0):
                        is_duplicate = True
                        break
                if not is_duplicate:
                    unique_detections.append(cand)
            detections = unique_detections

        if len(detections) <= 1:
            if debug_enabled and not detections:
                print(
                    "      [T-Junction Auto Debug] No landing accepted. "
                    f"thresholds={thresholds} stats={debug_stats}"
                )
            return detections
        detections.sort(key=lambda c: float(c.get("distance_m", 999999.0)))
        best = detections[0]
        second = detections[1]
        # Ambiguous projections around the same endpoint are intentionally not auto-accepted.
        if float(second.get("distance_m", 999999.0)) <= float(best.get("distance_m", 0.0)) + max(2.0, dedup_dist_m):
            print(
                "      [T-Junction Auto] Ambiguous short landings; skip auto acceptance. "
                f"best={best.get('distance_m'):.1f}m, second={second.get('distance_m'):.1f}m"
            )
            for cand in detections:
                cand["auto_accept"] = False
                if "candidate_origin_original" in cand:
                    cand["candidate_origin"] = cand.pop("candidate_origin_original")
            return []
        if debug_enabled:
            print(
                "      [T-Junction Auto Debug] Accepted best landing after ambiguity check. "
                f"thresholds={thresholds} stats={debug_stats}"
            )
        return [best]

    def _component_representative_direction(self, comp_edges):
        if not comp_edges:
            return None

        node_degree = {}
        for u, v, _ in comp_edges:
            node_degree[u] = node_degree.get(u, 0) + 1
            node_degree[v] = node_degree.get(v, 0) + 1

        endpoints = [n for n, d in node_degree.items() if d == 1]
        if len(endpoints) == 2:
            vec = np.array([
                endpoints[1][0] - endpoints[0][0],
                endpoints[1][1] - endpoints[0][1]
            ], dtype=float)
            if np.linalg.norm(vec) > 1e-12:
                return vec

        weighted_x = 0.0
        weighted_y = 0.0
        for u, v, data in comp_edges:
            geom = data.get("geometry")
            if geom is None:
                geom = LineString([u, v])
            coords = list(geom.coords)
            if len(coords) < 2:
                continue

            for i in range(len(coords) - 1):
                p0 = coords[i]
                p1 = coords[i + 1]
                dx = p1[0] - p0[0]
                dy = p1[1] - p0[1]
                seg_norm = math.sqrt(dx * dx + dy * dy)
                if seg_norm < 1e-12:
                    continue
                theta = math.atan2(dy, dx)
                seg_len_m = self._point_distance_m(p0, p1)
                weight = seg_len_m if seg_len_m > 1e-6 else seg_norm
                weighted_x += weight * math.cos(2.0 * theta)
                weighted_y += weight * math.sin(2.0 * theta)

        axis_norm = math.sqrt(weighted_x * weighted_x + weighted_y * weighted_y)
        if axis_norm < 1e-12:
            return None

        axis_theta = 0.5 * math.atan2(weighted_y, weighted_x)
        return np.array([math.cos(axis_theta), math.sin(axis_theta)], dtype=float)

    def _line_vector(self, geom):
        coords = list(geom.coords)
        if len(coords) < 2:
            return None
        return np.array([coords[-1][0] - coords[0][0], coords[-1][1] - coords[0][1]])

    def _axial_angle_diff(self, vec1, vec2):
        if vec1 is None or vec2 is None:
            return 180.0
        n1 = np.linalg.norm(vec1)
        n2 = np.linalg.norm(vec2)
        if n1 < 1e-12 or n2 < 1e-12:
            return 180.0
        cos_theta = np.dot(vec1, vec2) / (n1 * n2)
        cos_theta = max(-1.0, min(1.0, cos_theta))
        angle_deg = np.degrees(np.arccos(cos_theta))
        if angle_deg > 90.0:
            angle_deg = 180.0 - angle_deg
        return angle_deg

    def _dangling_direction(self, node, graph):
        if node not in graph.nodes():
            return None
        neighbors = list(graph.neighbors(node))
        if not neighbors:
            return None
        parent = neighbors[0]
        return np.array([node[0] - parent[0], node[1] - parent[1]])

    def _dominant_direction_near_geometry(self, geom, graph, excluded_fids=None, search_radius=80.0, min_edge_length=8.0):
        if geom is None or geom.is_empty:
            return None

        excluded_fids = set(excluded_fids or [])
        centroid = (geom.centroid.x, geom.centroid.y)
        min_lon, min_lat, max_lon, max_lat = self.calculate_bbox_from_center(centroid, search_radius)

        weighted_x = 0.0
        weighted_y = 0.0
        total_weight = 0.0

        for _, _, data in graph.edges(data=True):
            fid = data.get("fid")
            if fid in excluded_fids:
                continue

            edge_geom = data.get("geometry")
            if edge_geom is None:
                continue
            eb = edge_geom.bounds
            if eb[2] < min_lon or eb[3] < min_lat or eb[0] > max_lon or eb[1] > max_lat:
                continue

            edge_vec = self._line_vector(edge_geom)
            if edge_vec is None:
                continue

            edge_len = data.get("length", 0.0) or self._linestring_length_m(edge_geom)
            if edge_len < min_edge_length:
                continue

            theta = math.atan2(edge_vec[1], edge_vec[0])
            weighted_x += edge_len * math.cos(2.0 * theta)
            weighted_y += edge_len * math.sin(2.0 * theta)
            total_weight += edge_len

        if total_weight <= 1e-6:
            return None

        dominant_theta = 0.5 * math.atan2(weighted_y, weighted_x)
        return np.array([math.cos(dominant_theta), math.sin(dominant_theta)])

    def _geometry_to_local_xy(self, geom, ref_lat=None):
        """Approximate geometry in a local metric plane for length, overlap and buffer checks."""
        if geom is None or geom.is_empty:
            return None

        if ref_lat is None:
            ref_lat = geom.centroid.y
        cos_lat = math.cos(math.radians(ref_lat))
        meter_per_deg = 111320.0

        if geom.geom_type == "LineString":
            coords = [(pt[0] * cos_lat * meter_per_deg, pt[1] * meter_per_deg) for pt in geom.coords]
            return LineString(coords)
        if geom.geom_type == "Point":
            return Point(geom.x * cos_lat * meter_per_deg, geom.y * meter_per_deg)
        return None

    def _pair_corridor_occupied_by_existing_road(
            self,
            pair_geom,
            pair_vec,
            graph,
            excluded_fids=None,
            corridor_half_width_m=8.0,
            parallel_threshold=20.0,
            min_edge_length_m=8.0,
            min_overlap_ratio=0.25,
    ):
        """Check whether an existing, roughly parallel road occupies the middle of the candidate corridor."""
        excluded_fids = set(excluded_fids or [])
        if pair_geom is None or pair_geom.is_empty:
            return False

        pair_mid = (pair_geom.centroid.x, pair_geom.centroid.y)
        pair_len_m = self._linestring_length_m(pair_geom)
        pair_xy = self._geometry_to_local_xy(pair_geom, ref_lat=pair_mid[1])
        if pair_xy is None or pair_xy.length < 1e-6:
            return False

        corridor = pair_xy.buffer(corridor_half_width_m, cap_style=2)
        pair_start_xy = pair_xy.coords[0]
        pair_end_xy = pair_xy.coords[-1]
        qminx, qminy, qmaxx, qmaxy = self.calculate_bbox_from_center(
            pair_mid,
            corridor_half_width_m * 2.0 + pair_len_m * 0.5
        )

        for u, v, data in graph.edges(data=True):
            fid = data.get("fid")
            if fid in excluded_fids:
                continue

            edge_geom = data.get("geometry")
            if edge_geom is None:
                edge_geom = LineString([u, v])
            eb = edge_geom.bounds
            if eb[2] < qminx or eb[3] < qminy or eb[0] > qmaxx or eb[1] > qmaxy:
                continue

            edge_len = data.get("length", 0.0) or self._linestring_length_m(edge_geom)
            if edge_len < min_edge_length_m:
                continue

            edge_vec = self._line_vector(edge_geom)
            if edge_vec is None:
                continue
            if self._axial_angle_diff(edge_vec, pair_vec) > parallel_threshold:
                continue

            edge_xy = self._geometry_to_local_xy(edge_geom, ref_lat=pair_mid[1])
            if edge_xy is None or edge_xy.length < 1e-6:
                continue

            overlap = edge_xy.intersection(corridor)
            overlap_len = getattr(overlap, "length", 0.0)
            if overlap_len >= min_overlap_ratio * min(edge_xy.length, pair_xy.length):
                return True

        return False

    def _is_virtual_candidate_redundant_with_roads(
            self,
            pair_geom,
            pair_vec,
            graph,
            excluded_fids=None,
            corridor_half_width_m=2.5,
            nearby_parallel_max_lateral_m=10.0,
            parallel_threshold=15.0,
            min_covered_ratio=0.5,
            min_edge_length_m=8.0,
            sample_step_m=1.5,
            ignore_head_m=2.0,
            ignore_tail_m=2.0,
    ):
        """
        Detect whether a virtual candidate line is mostly covered by an existing
        nearby parallel-road bundle. Use only one final bundle-level coverage
        decision instead of applying overlap-like gates twice.
        """
        excluded_fids = set(excluded_fids or [])
        if pair_geom is None or pair_geom.is_empty or graph is None:
            return False

        pair_len_m = self._linestring_length_m(pair_geom)
        if pair_len_m < max(3.0, float(min_edge_length_m)):
            return False

        pair_mid = (pair_geom.centroid.x, pair_geom.centroid.y)
        pair_xy = self._geometry_to_local_xy(pair_geom, ref_lat=pair_mid[1])
        if pair_xy is None or pair_xy.length < 1e-6:
            return False

        search_radius_m = max(corridor_half_width_m * 2.0, nearby_parallel_max_lateral_m + 2.0) + pair_len_m * 0.6
        qminx, qminy, qmaxx, qmaxy = self.calculate_bbox_from_center(pair_mid, search_radius_m)

        nearby_parallel_edges_xy = []
        for u, v, data in graph.edges(data=True):
            fid = data.get("fid")
            if fid in excluded_fids:
                continue

            edge_geom = data.get("geometry")
            if edge_geom is None:
                edge_geom = LineString([u, v])
            eb = edge_geom.bounds
            if eb[2] < qminx or eb[3] < qminy or eb[0] > qmaxx or eb[1] > qmaxy:
                continue

            edge_len_m = data.get("length", 0.0) or self._linestring_length_m(edge_geom)
            if edge_len_m < min_edge_length_m:
                continue

            edge_vec = self._line_vector(edge_geom)
            if edge_vec is None:
                continue
            if self._axial_angle_diff(edge_vec, pair_vec) > parallel_threshold:
                continue

            edge_xy = self._geometry_to_local_xy(edge_geom, ref_lat=pair_mid[1])
            if edge_xy is None or edge_xy.length < 1e-6:
                continue
            if edge_xy.distance(pair_xy) > nearby_parallel_max_lateral_m:
                continue
            nearby_parallel_edges_xy.append((u, v, edge_xy))

        if not nearby_parallel_edges_xy:
            return False

        bundle_geoms = []
        bundle_graph = nx.Graph()
        for u, v, _ in nearby_parallel_edges_xy:
            bundle_graph.add_edge(u, v)
        for comp_nodes in nx.connected_components(bundle_graph):
            comp_nodes = set(comp_nodes)
            comp_edge_geoms = []
            for u, v, edge_xy in nearby_parallel_edges_xy:
                if u in comp_nodes and v in comp_nodes:
                    comp_edge_geoms.append(edge_xy)
            if comp_edge_geoms:
                bundle_geoms.append(unary_union(comp_edge_geoms))

        if not bundle_geoms:
            bundle_geoms = [edge_xy for _, _, edge_xy in nearby_parallel_edges_xy]

        start_m = min(ignore_head_m, pair_len_m * 0.15)
        end_m = pair_len_m - min(ignore_tail_m, pair_len_m * 0.10)
        if end_m <= start_m + 1e-6:
            start_m = 0.0
            end_m = pair_len_m

        n_samples = max(5, int((end_m - start_m) / max(0.5, sample_step_m)) + 1)
        covered = 0
        for i in range(n_samples):
            if n_samples == 1:
                dist_m = start_m
            else:
                dist_m = start_m + (end_m - start_m) * (i / float(n_samples - 1))
            p = pair_xy.interpolate(dist_m)
            min_d = min(p.distance(bundle_geom) for bundle_geom in bundle_geoms)
            if min_d <= corridor_half_width_m:
                covered += 1

        covered_ratio = covered / float(n_samples)
        return covered_ratio >= min_covered_ratio

    def _geometry_overlaps_unrelated_edges(
            self,
            geom,
            graph,
            allowed_endpoints,
            allowed_fids=None,
            angle_threshold=20.0,
            min_overlap_ratio=0.25,
    ):
        """Check a translated fragment for substantial overlap with unrelated roads."""
        allowed_endpoints = set(allowed_endpoints or [])
        allowed_fids = set(allowed_fids or [])
        if geom is None or geom.is_empty:
            return False

        ref_lat = geom.centroid.y
        geom_xy = self._geometry_to_local_xy(geom, ref_lat=ref_lat)
        if geom_xy is None or geom_xy.length < 1e-6:
            return False

        geom_vec = self._line_vector(geom)
        minx, miny, maxx, maxy = geom.bounds

        for u, v, data in graph.edges(data=True):
            fid = data.get("fid")
            if fid in allowed_fids:
                continue

            edge_geom = data.get("geometry")
            if edge_geom is None:
                edge_geom = LineString([u, v])
            eb = edge_geom.bounds
            if eb[2] < minx or eb[3] < miny or eb[0] > maxx or eb[1] > maxy:
                continue

            edge_vec = self._line_vector(edge_geom)
            if edge_vec is None or self._axial_angle_diff(edge_vec, geom_vec) > angle_threshold:
                continue

            edge_xy = self._geometry_to_local_xy(edge_geom, ref_lat=ref_lat)
            if edge_xy is None or edge_xy.length < 1e-6:
                continue

            overlap = geom_xy.intersection(edge_xy)
            overlap_len = getattr(overlap, "length", 0.0)
            if overlap_len >= min_overlap_ratio * min(geom_xy.length, edge_xy.length):
                return True

        return False

    def _geometry_crosses_unrelated_edges(self, geom, graph, allowed_endpoints):
        allowed_endpoints = set(allowed_endpoints)
        minx, miny, maxx, maxy = geom.bounds
        for u, v, data in graph.edges(data=True):
            if u in allowed_endpoints or v in allowed_endpoints:
                continue
            edge_geom = data.get("geometry")
            if edge_geom is None:
                edge_geom = LineString([u, v])
            eb = edge_geom.bounds
            if eb[2] < minx or eb[3] < miny or eb[0] > maxx or eb[1] > maxy:
                continue
            if geom.crosses(edge_geom):
                return True
        return False

    def _autosnap_has_geometry_risk(
            self,
            base_node,
            candidate,
            graph,
            max_cycle_perimeter_m=140.0,
            max_path_to_endpoint_m=120.0,
            min_cycle_path_m=3.0
    ):
        """
        Guard for Auto-Snap:
        1) reject obvious unrelated-edge crossing;
        2) reject short local cycles likely created by snapping to a nearby segment.
        """
        if graph is None or candidate is None:
            return False, ""

        cand_pt = candidate.get("coordinates")
        if not cand_pt or len(cand_pt) < 2:
            return False, ""
        cand_pt = (float(cand_pt[0]), float(cand_pt[1]))
        base_node = (float(base_node[0]), float(base_node[1]))

        pair_geom = LineString([base_node, cand_pt])
        if pair_geom.is_empty:
            return False, ""

        v_info = candidate.get("virtual_link_info", {}) or {}
        target_seg = v_info.get("target_segment")
        if not target_seg or len(target_seg) != 2:
            target_seg = None

        endpoint_nodes = []
        if target_seg:
            for p in target_seg:
                try:
                    ep = (float(p[0]), float(p[1]))
                except Exception:
                    continue
                if ep in graph.nodes():
                    endpoint_nodes.append(ep)

        direct_len = self._point_distance_m(base_node, cand_pt)

        for ep in endpoint_nodes:
            try:
                path_nodes = nx.shortest_path(graph, base_node, ep, weight="length")
                if len(set(path_nodes)) < 2:
                    continue
                path_len = nx.path_weight(graph, path_nodes, weight="length")
            except Exception:
                continue
            if path_len < float(min_cycle_path_m) or path_len > float(max_path_to_endpoint_m):
                continue
            seg_leg = self._point_distance_m(cand_pt, ep)
            cycle_perimeter = float(path_len) + float(seg_leg) + float(direct_len)
            if cycle_perimeter <= float(max_cycle_perimeter_m):
                cycle_nodes = [
                    [float(n[0]), float(n[1])]
                    for n in list(path_nodes) + [cand_pt, base_node]
                ]
                return True, (
                    f"small_local_cycle(perimeter={cycle_perimeter:.1f}m, "
                    f"path={path_len:.1f}m, nodes={cycle_nodes})"
                )

        v_info = candidate.get("virtual_link_info", {}) or {}
        if v_info.get("synthetic", False):
            nearby_nodes = []
            for n in graph.nodes():
                try:
                    d = self._point_distance_m(cand_pt, n)
                except Exception:
                    continue
                if d <= 12.0:
                    nearby_nodes.append((d, n))
            nearby_nodes.sort(key=lambda item: item[0])
            for _, ep in nearby_nodes[:8]:
                try:
                    path_nodes = nx.shortest_path(graph, base_node, ep, weight="length")
                    if len(set(path_nodes)) < 2:
                        continue
                    path_len = nx.path_weight(graph, path_nodes, weight="length")
                except Exception:
                    continue
                if path_len < float(min_cycle_path_m) or path_len > float(max_path_to_endpoint_m):
                    continue
                seg_leg = self._point_distance_m(cand_pt, ep)
                cycle_perimeter = float(path_len) + float(seg_leg) + float(direct_len)
                if cycle_perimeter <= float(max_cycle_perimeter_m):
                    cycle_nodes = [
                        [float(n[0]), float(n[1])]
                        for n in list(path_nodes) + [cand_pt, base_node]
                    ]
                    return True, (
                        f"small_local_cycle_synthetic(perimeter={cycle_perimeter:.1f}m, "
                        f"path={path_len:.1f}m, attach={seg_leg:.1f}m, nodes={cycle_nodes})"
                    )

        return False, ""

    def _autosnap_has_evidence_risk(
            self,
            candidate,
            max_flow_deviation_deg=35.0,
            min_coverage_ratio=0.25,
            min_verified_ratio=0.20
    ):
        """
        Hard Auto-Snap is only a shortcut for geometrically obvious near misses.
        When reliable trajectory evidence says the nearest node is borrowed or
        directionally mismatched, keep it as a soft candidate and let the normal
        vision/trajectory decision compare all options.
        """
        if not candidate:
            return False, ""

        report = candidate.get("report", {}) or {}
        if not report.get("flow_numeric_enabled", False):
            return False, ""

        reliability = str(report.get("flow_reliability", "NONE")).upper()
        if reliability in {"NONE", "LOW"}:
            return False, ""

        borrowed_risk = str(report.get("flow_borrowed_support_risk", "LOW")).upper()
        verdict = str(report.get("trajectory_support_verdict", "")).upper()
        reason = str(report.get("flow_borrowed_support_reason", ""))
        try:
            flow_deviation = float(report.get("flow_deviation_value", 999.0))
        except Exception:
            flow_deviation = 999.0
        try:
            coverage = float(report.get("flow_support_coverage_ratio", 0.0))
        except Exception:
            coverage = 0.0
        try:
            verified = float(report.get("flow_support_verified_ratio", 0.0))
        except Exception:
            verified = 0.0

        if borrowed_risk == "HIGH" or verdict == "BORROWED_RISK":
            return True, (
                "trajectory_borrowed_or_mismatched("
                f"risk={borrowed_risk}, verdict={verdict}, reason={reason}, "
                f"flow_deviation={flow_deviation:.1f}deg, "
                f"coverage={coverage:.3f}, verified={verified:.3f})"
            )

        if (
                flow_deviation > float(max_flow_deviation_deg)
                and coverage < float(min_coverage_ratio)
                and verified < float(min_verified_ratio)
        ):
            return True, (
                "trajectory_conflict("
                f"flow_deviation={flow_deviation:.1f}deg, "
                f"coverage={coverage:.3f}, verified={verified:.3f})"
            )

        return False, ""

    def _candidate_has_pre_llm_topology_risk(self, base_node, candidate, graph):
        """
        Filter only deterministic, obvious topology risks before the vision LLM.
        Softer redundancy and cluster-level cleanup remain downstream decisions.
        """
        if graph is None or candidate is None:
            return False, ""

        try:
            cand_pt = candidate.get("coordinates")
            cand_pt = (float(cand_pt[0]), float(cand_pt[1]))
            base_pt = (float(base_node[0]), float(base_node[1]))
        except Exception:
            return False, ""

        pair_geom = LineString([base_pt, cand_pt])
        if pair_geom.is_empty:
            return False, ""

        allowed_endpoints = {base_pt}
        if cand_pt in graph.nodes():
            allowed_endpoints.add(cand_pt)

        v_info = candidate.get("virtual_link_info", {}) or {}
        target_seg = v_info.get("target_segment")
        if target_seg and len(target_seg) == 2:
            for p in target_seg:
                try:
                    ep = (float(p[0]), float(p[1]))
                except Exception:
                    continue
                allowed_endpoints.add(ep)

        if self._geometry_crosses_unrelated_edges(pair_geom, graph, allowed_endpoints):
            return True, "crosses_unrelated_existing_road"

        risk, reason = self._autosnap_has_geometry_risk(
            base_node=base_pt,
            candidate=candidate,
            graph=graph,
        )
        if risk:
            return True, reason or "autosnap_geometry_risk"

        return False, ""

    def _clip_candidate_to_first_road_intersection(
            self,
            pair_geom,
            graph,
            excluded_fids=None,
            min_clip_distance_m=3.0,
    ):
        """
        Stop a synthetic candidate at the first intersection with an existing road.

        This keeps flow-virtual candidates from passing through multiple mapped
        roads and encourages them to terminate at the first plausible attachment.
        """
        excluded_fids = set(excluded_fids or [])
        if pair_geom is None or pair_geom.is_empty or graph is None:
            return None

        coords = list(pair_geom.coords)
        if len(coords) < 2:
            return None

        base_pt = coords[0]
        pair_len_m = self._linestring_length_m(pair_geom)
        if pair_len_m <= max(1.0, float(min_clip_distance_m)):
            return None

        minx, miny, maxx, maxy = pair_geom.bounds
        best = None

        def _iter_intersection_points(intersection_geom):
            if intersection_geom is None or intersection_geom.is_empty:
                return
            gtype = intersection_geom.geom_type
            if gtype == "Point":
                yield intersection_geom
            elif gtype == "MultiPoint":
                for g in intersection_geom.geoms:
                    yield g
            elif gtype == "GeometryCollection":
                for g in intersection_geom.geoms:
                    yield from _iter_intersection_points(g)
            elif gtype in ("LineString", "LinearRing"):
                line_coords = list(intersection_geom.coords)
                if line_coords:
                    yield Point(line_coords[0])
                    yield Point(line_coords[-1])
            elif gtype == "MultiLineString":
                for g in intersection_geom.geoms:
                    yield from _iter_intersection_points(g)

        for u, v, data in graph.edges(data=True):
            fid = data.get("fid")
            if fid in excluded_fids:
                continue

            edge_geom = data.get("geometry")
            if edge_geom is None:
                edge_geom = LineString([u, v])
            eb = edge_geom.bounds
            if eb[2] < minx or eb[3] < miny or eb[0] > maxx or eb[1] > maxy:
                continue

            inter = pair_geom.intersection(edge_geom)
            if inter.is_empty:
                continue

            for p in _iter_intersection_points(inter):
                pt = (float(p.x), float(p.y))
                dist_from_base_m = self._point_distance_m(base_pt, pt)
                if dist_from_base_m <= float(min_clip_distance_m):
                    continue
                if dist_from_base_m >= pair_len_m - 1e-6:
                    continue

                proj = pair_geom.project(p)
                if proj <= 1e-9:
                    continue

                if best is None or proj < best["proj"]:
                    best = {
                        "point": pt,
                        "proj": float(proj),
                        "distance_m": float(dist_from_base_m),
                        "fid": fid,
                    }

        return best

    def _snap_translated_geometry_to_pair(self, geom, endpoint_a, endpoint_b):
        coords = list(geom.coords)
        if len(coords) < 2:
            return geom

        start = coords[0]
        end = coords[-1]
        cost_direct = self._point_distance_m(start, endpoint_a) + self._point_distance_m(end, endpoint_b)
        cost_reverse = self._point_distance_m(start, endpoint_b) + self._point_distance_m(end, endpoint_a)
        if cost_reverse < cost_direct:
            endpoint_a, endpoint_b = endpoint_b, endpoint_a

        new_coords = [endpoint_a]
        if len(coords) > 2:
            new_coords.extend(coords[1:-1])
        new_coords.append(endpoint_b)
        return LineString(new_coords)

    def _generate_relocation_candidates(
            self,
            component,
            graph,
            global_used_pairs=None,
            top_k=3,
            angle_threshold=15.0,
            endpoint_dir_threshold=25.0,
            midpoint_threshold=35.0,
            length_ratio_min=0.5,
            length_ratio_max=1.8,
            endpoint_snap_threshold=18.0,
            allow_skip=False,
    ):
        global_used_pairs = set(global_used_pairs or set())
        geom = component["geom"]
        frag_len = component["frag_len"]
        frag_vec = component["frag_vec"]
        frag_mid = component["frag_mid"]
        comp = component["comp"]
        local_dangling_nodes = component["local_dangling_nodes"]

        candidates = []
        for i in range(len(local_dangling_nodes)):
            n1 = local_dangling_nodes[i]
            for j in range(i + 1, len(local_dangling_nodes)):
                n2 = local_dangling_nodes[j]

                pair_key = tuple(sorted((n1, n2)))
                if pair_key in global_used_pairs:
                    continue

                pair_geom = LineString([n1, n2])
                pair_len = self._linestring_length_m(pair_geom)
                if pair_len < frag_len * length_ratio_min or pair_len > frag_len * length_ratio_max:
                    continue

                pair_vec = self._line_vector(pair_geom)
                angle_diff = self._axial_angle_diff(frag_vec, pair_vec)
                if angle_diff > angle_threshold:
                    continue

                dir1 = self._dangling_direction(n1, graph)
                dir2 = self._dangling_direction(n2, graph)
                if dir1 is None or dir2 is None:
                    continue
                if self._axial_angle_diff(dir1, pair_vec) > endpoint_dir_threshold:
                    continue
                if self._axial_angle_diff(dir2, pair_vec) > endpoint_dir_threshold:
                    continue

                if self._pair_corridor_occupied_by_existing_road(
                        pair_geom,
                        pair_vec,
                        graph,
                        excluded_fids=component["comp_fids"],
                ):
                    continue

                pair_mid = (pair_geom.centroid.x, pair_geom.centroid.y)
                midpoint_shift = self._point_distance_m(frag_mid, pair_mid)
                if midpoint_shift > midpoint_threshold:
                    continue

                translated = translate(geom, xoff=pair_mid[0] - frag_mid[0], yoff=pair_mid[1] - frag_mid[1])
                translated_coords = list(translated.coords)
                if len(translated_coords) < 2:
                    continue

                start = translated_coords[0]
                end = translated_coords[-1]
                snap_cost_direct = self._point_distance_m(start, n1) + self._point_distance_m(end, n2)
                snap_cost_reverse = self._point_distance_m(start, n2) + self._point_distance_m(end, n1)
                endpoint_residual = min(snap_cost_direct, snap_cost_reverse)
                if endpoint_residual > endpoint_snap_threshold * 2:
                    continue

                snapped = self._snap_translated_geometry_to_pair(translated, n1, n2)
                if self._geometry_crosses_unrelated_edges(snapped, graph, allowed_endpoints=set(comp) | {n1, n2}):
                    continue
                if self._geometry_overlaps_unrelated_edges(
                        snapped,
                        graph,
                        allowed_endpoints=set(comp) | {n1, n2},
                        allowed_fids=component["comp_fids"],
                ):
                    continue

                score = angle_diff * 3.0 + midpoint_shift * 0.8 + abs(pair_len - frag_len) * 0.4 + endpoint_residual
                candidates.append({
                    "kind": "move",
                    "score": score,
                    "pair": pair_key,
                    "geometry": snapped,
                    "after_mid": (snapped.centroid.x, snapped.centroid.y)
                })

        candidates.sort(key=lambda x: x["score"])
        candidates = candidates[:top_k]

        if allow_skip:
            skip_penalty = (candidates[0]["score"] + 20.0) if candidates else 60.0
            candidates.append({
                "kind": "skip",
                "score": skip_penalty,
                "pair": None,
                "geometry": None,
                "after_mid": component["frag_mid"]
            })
        return candidates

    def relocate_misaligned_fragments(
            self,
            max_component_length=45.0,
            search_radius=80.0,
            local_direction_threshold=20.0,
            angle_threshold=15.0,
            endpoint_dir_threshold=25.0,
            midpoint_threshold=35.0,
            length_ratio_min=0.5,
            length_ratio_max=1.8,
            endpoint_snap_threshold=18.0,
    ):
        """Realign short isolated fragments using a high-confidence pair of gap endpoints."""
        G = self.env.road_graph
        if G is None:
            return {
                "relocated_count": 0,
                "candidate_count": 0,
                "skipped_ambiguous_count": 0,
                "skipped_no_match_count": 0
            }

        vector_map = self.env.vector_map
        components = list(nx.connected_components(G))
        dangling_nodes = [n for n, d in G.degree() if d == 1]

        relocation_components = []
        rows_to_drop = set()
        rows_to_add = []
        relocated_count = 0
        candidate_count = 0
        skipped_ambiguous_count = 0
        skipped_no_match_count = 0
        relocated_records = []
        unresolved_records = []

        for comp in components:
            comp_edges = list(G.edges(comp, data=True))
            if not comp_edges:
                continue

            comp_degrees = {n: G.degree(n) for n in comp}
            if any(d > 2 for d in comp_degrees.values()):
                continue

            end_nodes = [n for n, d in comp_degrees.items() if d == 1]
            if len(end_nodes) != 2:
                continue

            comp_fids = []
            comp_lines = []
            for u, v, data in comp_edges:
                fid = data.get("fid")
                if fid is None or fid not in vector_map.index:
                    comp_fids = []
                    break
                geom = vector_map.at[fid, "geometry"]
                if geom is None or geom.geom_type != "LineString":
                    comp_fids = []
                    break
                comp_fids.append(fid)
                comp_lines.append(geom)

            if not comp_fids:
                continue

            total_len = sum(self._linestring_length_m(line) for line in comp_lines)
            frag_len = total_len
            if frag_len < 3.0 or frag_len > max_component_length:
                continue

            try:
                merged_geom = linemerge(comp_lines)
            except Exception:
                merged_geom = None

            if merged_geom is not None and merged_geom.geom_type == "LineString":
                geom = merged_geom
            else:
                try:
                    node_path = nx.shortest_path(G, source=end_nodes[0], target=end_nodes[1])
                    geom = LineString(node_path)
                except Exception:
                    continue

            if geom is None or geom.geom_type != "LineString":
                continue

            candidate_count += 1
            frag_vec = self._line_vector(geom)
            frag_mid = (geom.centroid.x, geom.centroid.y)

            local_dangling_nodes = [
                n for n in dangling_nodes
                if n not in comp and self._point_distance_m(frag_mid, n) <= search_radius
            ]
            if len(local_dangling_nodes) < 2:
                skipped_no_match_count += 1
                unresolved_records.append({
                    "component_fids": [int(x) for x in comp_fids],
                    "coords": [list(pt) for pt in geom.coords],
                    "reason": "no_local_access_pair"
                })
                continue

            local_main_dir = self._dominant_direction_near_geometry(
                geom,
                G,
                excluded_fids=comp_fids,
                search_radius=search_radius
            )
            if local_main_dir is not None and self._axial_angle_diff(frag_vec, local_main_dir) > local_direction_threshold:
                skipped_no_match_count += 1
                unresolved_records.append({
                    "component_fids": [int(x) for x in comp_fids],
                    "coords": [list(pt) for pt in geom.coords],
                    "reason": "local_direction_mismatch"
                })
                continue

            relocation_components.append({
                "comp": set(comp),
                "comp_fids": comp_fids,
                "geom": geom,
                "frag_len": frag_len,
                "frag_vec": frag_vec,
                "frag_mid": frag_mid,
                "local_dangling_nodes": local_dangling_nodes
            })

        used_pairs = set()
        for component in relocation_components:
            candidates = self._generate_relocation_candidates(
                component,
                G,
                global_used_pairs=used_pairs,
                top_k=3,
                angle_threshold=angle_threshold,
                endpoint_dir_threshold=endpoint_dir_threshold,
                midpoint_threshold=midpoint_threshold,
                length_ratio_min=length_ratio_min,
                length_ratio_max=length_ratio_max,
                endpoint_snap_threshold=endpoint_snap_threshold,
            )

            if not candidates:
                skipped_no_match_count += 1
                unresolved_records.append({
                    "component_fids": [int(x) for x in component["comp_fids"]],
                    "coords": [list(pt) for pt in component["geom"].coords],
                    "reason": "no_match"
                })
                continue

            best_option = candidates[0]
            second_option = candidates[1] if len(candidates) > 1 else None

            if second_option is not None and second_option["score"] <= best_option["score"] * 1.15:
                skipped_ambiguous_count += 1
                unresolved_records.append({
                    "component_fids": [int(x) for x in component["comp_fids"]],
                    "coords": [list(pt) for pt in component["geom"].coords],
                    "reason": "ambiguous_match"
                })
                continue

            comp_fids = component["comp_fids"]
            geom = component["geom"]
            rows_to_drop.update(comp_fids)
            anchor_fid = comp_fids[0]
            new_row = vector_map.loc[[anchor_fid]].copy()
            new_row.at[anchor_fid, "geometry"] = best_option["geometry"]
            if "type" in new_row.columns:
                new_row.at[anchor_fid, "type"] = str(new_row.at[anchor_fid, "type"]) if pd.notna(new_row.at[anchor_fid, "type"]) else "original"
            rows_to_add.append(new_row)
            relocated_records.append({
                "component_fids": [int(x) for x in comp_fids],
                "before_coords": [list(pt) for pt in geom.coords],
                "after_coords": [list(pt) for pt in best_option["geometry"].coords],
                "target_pair": [[float(pt[0]), float(pt[1])] for pt in best_option["pair"]]
            })
            relocated_count += 1
            used_pairs.add(best_option["pair"])

        if rows_to_drop:
            self.env.vector_map = self.env.vector_map.drop(index=list(rows_to_drop))
            if rows_to_add:
                self.env.vector_map = pd.concat([self.env.vector_map] + rows_to_add, ignore_index=True)
            self.env.vector_map = self.env.vector_map.reset_index(drop=True)
            self.env.road_graph = self.env._build_topology_graph(self.env.vector_map)

        return {
            "relocated_count": relocated_count,
            "candidate_count": candidate_count,
            "skipped_ambiguous_count": skipped_ambiguous_count,
            "skipped_no_match_count": skipped_no_match_count,
            "relocated_records": relocated_records,
            "unresolved_records": unresolved_records
        }

    def _extract_primary_linestring(self, lines):
        if not lines:
            return None
        if len(lines) == 1:
            line = lines[0]
            return line if isinstance(line, LineString) else None

        try:
            merged = linemerge(lines)
        except Exception:
            merged = None

        if merged is not None:
            if merged.geom_type == "LineString":
                return merged
            if merged.geom_type == "MultiLineString":
                geoms = list(merged.geoms)
                if geoms:
                    return max(geoms, key=lambda g: self._linestring_length_m(g))

        valid_lines = [g for g in lines if isinstance(g, LineString)]
        if not valid_lines:
            return None
        return max(valid_lines, key=lambda g: self._linestring_length_m(g))

    def _line_interval_on_ref_axis(self, ref_geom, other_geom):
        """
        Project other_geom onto ref_geom axis in local-meter space.
        Returns (ref_interval, other_interval), both in meters.
        """
        if ref_geom is None or other_geom is None:
            return None, None

        ref_lat = ref_geom.centroid.y
        ref_xy = self._geometry_to_local_xy(ref_geom, ref_lat=ref_lat)
        other_xy = self._geometry_to_local_xy(other_geom, ref_lat=ref_lat)
        if ref_xy is None or other_xy is None:
            return None, None
        if ref_xy.geom_type != "LineString" or other_xy.geom_type != "LineString":
            return None, None

        ref_coords = list(ref_xy.coords)
        if len(ref_coords) < 2:
            return None, None

        sx, sy = ref_coords[0]
        ex, ey = ref_coords[-1]
        ux = ex - sx
        uy = ey - sy
        norm = math.sqrt(ux * ux + uy * uy)
        if norm < 1e-6:
            return None, None
        ux /= norm
        uy /= norm

        def _interval(line):
            vals = [((x - sx) * ux + (y - sy) * uy) for x, y in list(line.coords)]
            return float(min(vals)), float(max(vals))

        return _interval(ref_xy), _interval(other_xy)

    @staticmethod
    def _merge_intervals_m(intervals, max_gap_m=0.0):
        if not intervals:
            return []
        ordered = sorted(intervals, key=lambda x: x[0])
        merged = []
        cur_s, cur_e = ordered[0]
        for s, e in ordered[1:]:
            if s <= cur_e + max_gap_m:
                cur_e = max(cur_e, e)
            else:
                merged.append((cur_s, cur_e))
                cur_s, cur_e = s, e
        merged.append((cur_s, cur_e))
        return merged

    def _bundle_parallel_host_metrics(self, comp_geom, host_entries, bridge_gap_m=12.0):
        """
        Summarize multiple nearby parallel host segments as one bundle.
        """
        if comp_geom is None or not host_entries:
            return None

        ref_iv, _ = self._line_interval_on_ref_axis(comp_geom, comp_geom)
        if ref_iv is None:
            return None
        c0, c1 = ref_iv
        comp_axis_len = max(1e-6, c1 - c0)

        host_intervals = []
        nearest_axial_gap = float("inf")
        total_host_len = 0.0
        max_host_len = 0.0
        min_lateral_gap = float("inf")
        angle_vals = []
        rep_host = None
        rep_score = None

        for h in host_entries:
            host_geom = h.get("geometry")
            _, host_iv = self._line_interval_on_ref_axis(comp_geom, host_geom)
            if host_iv is None:
                continue
            h0, h1 = host_iv
            host_intervals.append((h0, h1))

            host_len = float(h.get("length_m", 0.0))
            total_host_len += host_len
            max_host_len = max(max_host_len, host_len)

            lateral_gap = float(h.get("lateral_gap_m", 999.0))
            angle_diff = float(h.get("angle_diff", 999.0))
            min_lateral_gap = min(min_lateral_gap, lateral_gap)
            angle_vals.append(angle_diff)

            # 0 means interval overlaps candidate axis span.
            if h1 < c0:
                axial_gap = c0 - h1
            elif h0 > c1:
                axial_gap = h0 - c1
            else:
                axial_gap = 0.0
            nearest_axial_gap = min(nearest_axial_gap, axial_gap)

            s = lateral_gap + 0.2 * angle_diff
            if rep_score is None or s < rep_score:
                rep_score = s
                rep_host = h

        if not host_intervals:
            return None

        merged_host = self._merge_intervals_m(host_intervals, max_gap_m=float(bridge_gap_m))
        covered_len = 0.0
        for hs, he in merged_host:
            covered_len += max(0.0, min(he, c1) - max(hs, c0))
        coverage_ratio = covered_len / comp_axis_len

        mean_angle = float(sum(angle_vals) / max(1, len(angle_vals)))
        return {
            "host_count": int(len(host_entries)),
            "total_host_len_m": float(total_host_len),
            "max_host_len_m": float(max_host_len),
            "min_lateral_gap_m": float(min_lateral_gap if min_lateral_gap < 1e8 else 999.0),
            "mean_angle_diff_deg": float(mean_angle),
            "nearest_axial_gap_m": float(nearest_axial_gap if nearest_axial_gap < 1e8 else 999.0),
            "coverage_ratio": float(coverage_ratio),
            "bundle_intervals": merged_host,
            "rep_host": rep_host
        }

    def _edge_linestring_from_data(self, u, v, data):
        geom = data.get("geometry") if isinstance(data, dict) else None
        if geom is None:
            geom = LineString([u, v])
        if geom is None or geom.is_empty:
            return None
        if geom.geom_type == "LineString":
            return geom
        if geom.geom_type == "MultiLineString":
            return self._extract_primary_linestring(list(geom.geoms))
        return None

    def _collect_host_corridor_from_seed(
            self,
            graph,
            seed_u,
            seed_v,
            excluded_fids,
            comp_xy,
            ref_lat,
            max_length_m,
            max_edges,
            max_lateral_gap_m,
    ):
        excluded_fids = set(excluded_fids or [])
        corridor = {}

        def _edge_key(a, b):
            return tuple(sorted((tuple(a), tuple(b))))

        def _edge_payload(a, b):
            data = graph.get_edge_data(a, b)
            return data if isinstance(data, dict) else {}

        def _edge_ok(a, b):
            data = _edge_payload(a, b)
            fid = data.get("fid")
            if fid in excluded_fids:
                return False
            geom = self._edge_linestring_from_data(a, b, data)
            if geom is None:
                return False
            edge_xy = self._geometry_to_local_xy(geom, ref_lat=ref_lat)
            if edge_xy is None:
                return False
            return float(comp_xy.distance(edge_xy)) <= float(max_lateral_gap_m)

        def _add_edge(a, b):
            if not _edge_ok(a, b):
                return False
            key = _edge_key(a, b)
            if key in corridor:
                return True
            data = _edge_payload(a, b)
            edge_len = float(data.get("length", self._point_distance_m(a, b)))
            if sum(item[3] for item in corridor.values()) + edge_len > float(max_length_m):
                return False
            if len(corridor) >= int(max_edges):
                return False
            corridor[key] = (a, b, data, edge_len)
            return True

        if not _add_edge(seed_u, seed_v):
            return []

        for start, prev in ((seed_u, seed_v), (seed_v, seed_u)):
            cur = start
            last = prev
            while True:
                try:
                    if int(graph.degree(cur)) != 2:
                        break
                except Exception:
                    break
                next_nodes = [n for n in graph.neighbors(cur) if n != last]
                if len(next_nodes) != 1:
                    break
                nxt = next_nodes[0]
                if _edge_key(cur, nxt) in corridor:
                    break
                if not _add_edge(cur, nxt):
                    break
                last, cur = cur, nxt

        return list(corridor.values())

    def _collect_parallel_host_corridors(
            self,
            graph,
            comp_geom,
            comp_fids,
            search_radius,
            parallel_angle_deg,
            max_lateral_gap_m,
            min_host_segment_len_m,
            max_corridor_length_m=140.0,
            max_corridor_edges=24,
            corridor_lateral_slack_m=8.0,
    ):
        if graph is None or comp_geom is None or comp_geom.is_empty:
            return []

        comp_mid = (comp_geom.centroid.x, comp_geom.centroid.y)
        min_lon, min_lat, max_lon, max_lat = self.calculate_bbox_from_center(comp_mid, search_radius)
        comp_xy = self._geometry_to_local_xy(comp_geom, ref_lat=comp_mid[1])
        if comp_xy is None:
            return []

        comp_edges_like = [(None, None, {"geometry": comp_geom, "length": self._linestring_length_m(comp_geom)})]
        comp_vec = self._component_representative_direction(comp_edges_like)
        if comp_vec is None:
            comp_vec = self._line_vector(comp_geom)
        if comp_vec is None:
            return []

        seed_edges = []
        for u, v, data in graph.edges(data=True):
            fid = data.get("fid")
            if fid in set(comp_fids or []):
                continue

            host_geom = self._edge_linestring_from_data(u, v, data)
            if host_geom is None:
                continue
            hb = host_geom.bounds
            if hb[2] < min_lon or hb[3] < min_lat or hb[0] > max_lon or hb[1] > max_lat:
                continue
            host_xy = self._geometry_to_local_xy(host_geom, ref_lat=comp_mid[1])
            if host_xy is None:
                continue
            if float(comp_xy.distance(host_xy)) > float(max_lateral_gap_m) + float(corridor_lateral_slack_m):
                continue
            seed_edges.append((u, v, data))

        corridor_by_fids = {}
        for u, v, data in seed_edges:
            corridor_edges = self._collect_host_corridor_from_seed(
                graph=graph,
                seed_u=u,
                seed_v=v,
                excluded_fids=comp_fids,
                comp_xy=comp_xy,
                ref_lat=comp_mid[1],
                max_length_m=max_corridor_length_m,
                max_edges=max_corridor_edges,
                max_lateral_gap_m=float(max_lateral_gap_m) + float(corridor_lateral_slack_m),
            )
            if not corridor_edges:
                continue

            fids = tuple(sorted(
                int(item[2].get("fid"))
                for item in corridor_edges
                if item[2].get("fid") is not None
            ))
            if not fids or fids in corridor_by_fids:
                continue

            lines = []
            total_len = 0.0
            edge_payloads = []
            for a, b, edge_data, edge_len in corridor_edges:
                geom = self._edge_linestring_from_data(a, b, edge_data)
                if geom is not None:
                    lines.append(geom)
                    edge_payloads.append((a, b, edge_data))
                    total_len += float(edge_len)
            if total_len < float(min_host_segment_len_m):
                continue
            corridor_geom = self._extract_primary_linestring(lines)
            if corridor_geom is None or corridor_geom.is_empty:
                continue

            corridor_vec = self._component_representative_direction(edge_payloads)
            if corridor_vec is None:
                corridor_vec = self._line_vector(corridor_geom)
            angle_diff = self._axial_angle_diff(comp_vec, corridor_vec)
            if angle_diff > float(parallel_angle_deg):
                continue

            corridor_xy = self._geometry_to_local_xy(corridor_geom, ref_lat=comp_mid[1])
            if corridor_xy is None:
                continue
            lateral_gap = float(comp_xy.distance(corridor_xy))
            if lateral_gap > float(max_lateral_gap_m):
                continue

            corridor_by_fids[fids] = {
                "fid": fids[0],
                "fids": list(fids),
                "geometry": corridor_geom,
                "length_m": float(total_len),
                "angle_diff": float(angle_diff),
                "lateral_gap_m": float(lateral_gap),
                "edge_count": int(len(corridor_edges)),
            }

        return list(corridor_by_fids.values())

    def prune_sidecar_fragments(
            self,
            max_component_length=55.0,
            min_component_length=5.0,
            max_component_edges=3,
            search_radius=18.0,
            parallel_angle_deg=12.0,
            max_lateral_gap_m=20.0,
            min_overlap_ratio=0.60,
            host_min_length_m=30.0,
            host_length_ratio=1.8,
            bundle_bridge_gap_m=12.0,
            bundle_axial_gap_tolerance_m=10.0,
            min_host_segment_len_m=8.0,
    ):
        """
        Remove short isolated "sidecar" fragments running parallel to nearby major roads.
        This detector intentionally does NOT use trajectory support, to avoid dense-main-road leakage.
        """
        G = self.env.road_graph
        vector_map = self.env.vector_map
        if G is None or vector_map is None or len(vector_map) == 0:
            return {
                "candidate_count": 0,
                "pruned_component_count": 0,
                "pruned_edge_count": 0,
                "pruned_records": []
            }

        components = list(nx.connected_components(G))
        fids_to_drop = set()
        candidate_count = 0
        pruned_count = 0
        pruned_records = []

        for comp in components:
            comp_edges = list(G.edges(comp, data=True))
            if not comp_edges:
                continue
            if len(comp_edges) > int(max_component_edges):
                continue

            comp_degrees = {n: G.degree(n) for n in comp}
            if any(d > 2 for d in comp_degrees.values()):
                continue
            end_nodes = [n for n, d in comp_degrees.items() if d == 1]
            if len(end_nodes) != 2:
                continue

            comp_fids = []
            comp_lines = []
            comp_len = 0.0
            valid_component = True
            for u, v, data in comp_edges:
                fid = data.get("fid")
                if fid is None or fid not in vector_map.index:
                    valid_component = False
                    break
                geom = vector_map.at[fid, "geometry"]
                if geom is None:
                    valid_component = False
                    break
                if geom.geom_type == "LineString":
                    line = geom
                elif geom.geom_type == "MultiLineString":
                    line = self._extract_primary_linestring(list(geom.geoms))
                else:
                    valid_component = False
                    break
                if line is None or line.is_empty:
                    valid_component = False
                    break
                comp_fids.append(fid)
                comp_lines.append(line)
                comp_len += data.get("length", 0.0) or self._linestring_length_m(line)

            if not valid_component or not comp_fids:
                continue
            if comp_len < float(min_component_length) or comp_len > float(max_component_length):
                continue

            comp_geom = self._extract_primary_linestring(comp_lines)
            if comp_geom is None or comp_geom.is_empty:
                continue
            comp_vec = self._line_vector(comp_geom)
            if comp_vec is None:
                continue

            candidate_count += 1
            host_entries = self._collect_parallel_host_corridors(
                graph=G,
                comp_geom=comp_geom,
                comp_fids=comp_fids,
                search_radius=search_radius,
                parallel_angle_deg=parallel_angle_deg,
                max_lateral_gap_m=max_lateral_gap_m,
                min_host_segment_len_m=min_host_segment_len_m,
            )
            if not host_entries:
                continue

            bundle = self._bundle_parallel_host_metrics(
                comp_geom,
                host_entries,
                bridge_gap_m=float(bundle_bridge_gap_m)
            )
            if bundle is None:
                continue

            length_ok = (
                bundle["total_host_len_m"] >= comp_len * float(host_length_ratio)
                or bundle["max_host_len_m"] >= float(host_min_length_m)
            )
            if not length_ok:
                continue

            coverage_ok = bundle["coverage_ratio"] >= float(min_overlap_ratio)
            gap_bridge_ok = (
                bundle["nearest_axial_gap_m"] <= float(bundle_axial_gap_tolerance_m)
                and bundle["max_host_len_m"] >= float(host_min_length_m)
            )
            if not (coverage_ok or gap_bridge_ok):
                continue

            for fid in comp_fids:
                fids_to_drop.add(fid)
            pruned_count += 1
            rep_host = bundle.get("rep_host") or {}
            pruned_records.append({
                "component_fids": [int(x) for x in comp_fids],
                "component_length_m": float(round(comp_len, 2)),
                "component_coords": [list(pt) for pt in comp_geom.coords],
                "host_fid": int(rep_host["fid"]) if rep_host.get("fid") is not None else None,
                "host_length_m": float(round(rep_host.get("length_m", 0.0), 2)),
                "angle_diff_deg": float(round(bundle.get("mean_angle_diff_deg", 0.0), 1)),
                "lateral_gap_m": float(round(bundle.get("min_lateral_gap_m", 0.0), 2)),
                "overlap_ratio": float(round(bundle.get("coverage_ratio", 0.0), 2)),
                "bundle_host_count": int(bundle.get("host_count", 0)),
                "bundle_total_length_m": float(round(bundle.get("total_host_len_m", 0.0), 2)),
                "bundle_nearest_axial_gap_m": float(round(bundle.get("nearest_axial_gap_m", 0.0), 2))
            })

        if fids_to_drop:
            self.env.vector_map = self.env.vector_map.drop(index=list(fids_to_drop))
            self.env.vector_map = self.env.vector_map.reset_index(drop=True)
            self.env.road_graph = self.env._build_topology_graph(self.env.vector_map)

        return {
            "candidate_count": int(candidate_count),
            "pruned_component_count": int(pruned_count),
            "pruned_edge_count": int(len(fids_to_drop)),
            "pruned_records": pruned_records
        }

    def process_single_candidate_node(self, vision_llm, road_graph, link_generator, base_node, extra_rules, mode, excluded_targets=None, base_record=None, defer_decision=False):
        """Prepare candidates and local evidence for one seed. Optionally defer the vision decision."""
        base_node = tuple(base_node)
        excluded_targets = list(excluded_targets or [])
        base_record = base_record or {}
        traj_usage_mode = get_traj_usage_mode()
        use_traj = traj_usage_mode != "none"
        use_traj_flow = traj_usage_mode == "flow"
        use_flow_virtual_candidate = is_flow_virtual_candidate_enabled()

        if road_graph is None:
            return {"error": "road_graph 尚未初始化，请先调用 env._load_map()"}
        base_type = str(base_record.get("type", "dead_end"))
        allow_off_graph_base = base_type == "trajectory_seed_point"
        if base_node not in road_graph.nodes() and not allow_off_graph_base:
            return {"error": f"基准节点 {base_node} 不在路网中"}
        flow_meta = {
            "reliability": "NONE",
            "quality_note": "No trajectory evidence available.",
            "candidate_count": 0,
            "valid_candidate_count": 0,
            "flow_vector_count": 0,
            "unique_traj_count": 0,
            "top_confidence": 0.0,
            "second_confidence": 0.0,
            "top_flow_count": 0,
            "allow_flow_virtual": False,
            "max_multi_select": 1
        }
        if use_traj_flow:
            flow_payload = self.get_dominant_flow_features(base_node, return_debug=True)
            if isinstance(flow_payload, str):
                dominant_flows = flow_payload
                flow_vectors = []
            else:
                dominant_flows = flow_payload.get("dominant_flows", [])
                flow_vectors = flow_payload.get("flow_vectors", [])
                flow_meta.update(flow_payload.get("flow_meta", {}))
        else:
            dominant_flows = []
            flow_vectors = []
            if use_traj:
                flow_meta["quality_note"] = "Trajectory flow evidence disabled by TRAJ_USAGE_MODE=naive."
            else:
                flow_meta["quality_note"] = "Trajectory evidence disabled by use_traj=false."
        # Estimate the incoming direction from the predecessor.
        neighbors = list(road_graph.neighbors(base_node)) if base_node in road_graph.nodes() else []
        if not neighbors and not allow_off_graph_base:
            return {"error": f"Base node {base_node} is isolated."}
        if allow_off_graph_base:
            preferred_bearing = base_record.get("target_bearing")
            if preferred_bearing is None and base_record.get("dominant_flow_angles"):
                preferred_bearing = base_record["dominant_flow_angles"][0]
            if preferred_bearing is None:
                preferred_bearing = 0.0
            theta = math.radians(float(preferred_bearing))
            cos_lat = max(abs(math.cos(math.radians(base_node[1]))), 1e-6)
            back_x = -10.0 * math.cos(theta)
            back_y = -10.0 * math.sin(theta)
            f_node = self._local_xy_m_to_lonlat(back_x, back_y, base_node, cos_lat=cos_lat)
        elif base_type == "dead_end" or len(neighbors) == 1:
            f_node = neighbors[0]
        else:
            preferred_bearing = base_record.get("target_bearing")
            if preferred_bearing is None and base_record.get("dominant_flow_angles"):
                preferred_bearing = base_record["dominant_flow_angles"][0]
            if preferred_bearing is None:
                f_node = neighbors[0]
            else:
                f_node = min(
                    neighbors,
                    key=lambda nb: self._circular_angle_diff_deg(
                        preferred_bearing,
                        self._bearing_deg(base_node, nb)
                    )
                )

        candidates = self.build_candidates_for_base_record(base_record, road_graph, link_generator)
        had_geometric_candidates = len(candidates) > 0
        if not candidates:
            _log.debug(f"      [Geometric] No candidates for base type '{base_type}'.")
        # Exclude rejected targets before rendering candidate cards.
        valid_candidate = []
        for candidate in candidates:
            # Compare distances to tolerate floating-point differences in rejected targets.
            candidate_coor = candidate['coordinates']
            is_excluded = False
            for ex_point in excluded_targets:
                dist = ((candidate_coor[0] - ex_point[0]) ** 2 + (candidate_coor[1] - ex_point[1]) ** 2) ** 0.5
                if dist < 0.00001:
                    is_excluded = True
                    break
            if not is_excluded:
                valid_candidate.append(candidate)

        incoming_vec = (f_node[0] - base_node[0], f_node[1] - base_node[1])
        synth_result = {
            "candidates": [],
            "summary": {
                "reason": "flow_virtual_disabled_by_low_reliability",
                "flow_reliability": flow_meta.get("reliability", "NONE")
            }
        }
        if use_traj_flow and use_flow_virtual_candidate and flow_meta.get("allow_flow_virtual", False):
            synth_result = self.synthesize_flow_virtual_candidates(
                base_node=base_node,
                dominant_flows=dominant_flows,
                flow_vectors=flow_vectors,
                road_graph=road_graph,
                existing_candidates=valid_candidate,
                incoming_vec=incoming_vec,
                incoming_block_angle_deg=35.0,
                flow_confidence_min=0.30,
                mismatch_angle_deg=20.0,
                flow_align_gate_deg=20.0,
                corridor_half_width_m=8.0,
                bin_size_m=2.0,
                min_bin_support=5,
                max_gap_bins=2,
                min_run_bins=3,
                min_endpoint_m=5.0,
                max_endpoint_m=70.0,
                start_anchor_max_m=12.0,
                dedup_dist_m=6.0
            )
        elif use_traj_flow and not use_flow_virtual_candidate:
            synth_result["summary"]["reason"] = "flow_virtual_disabled_by_config"
            _log.debug("      [Flow-Virtual] Skipped because ENABLE_FLOW_VIRTUAL_CANDIDATE=false.")
        elif use_traj_flow:
            _log.debug(
                "      [Flow-Virtual] Skipped due to low trajectory reliability: "
                f"{flow_meta.get('reliability', 'NONE')}. {flow_meta.get('quality_note', '')}"
            )
        elif use_traj:
            _log.debug("      [Flow-Virtual] Skipped because TRAJ_USAGE_MODE=naive.")
        else:
            _log.debug("      [Flow-Virtual] Skipped because use_traj=false.")
        flow_virtual_candidates = synth_result.get("candidates", [])
        flow_virtual_overlay_url = None
        if flow_virtual_candidates:
            _log.debug(f"      [Flow-Virtual] Added {len(flow_virtual_candidates)} synthetic candidates.")
            for cand in flow_virtual_candidates:
                cand.setdefault("candidate_origin", "flow_virtual")
                cand.setdefault("visual_color", "deepskyblue")
                risk, risk_reason = self._autosnap_has_geometry_risk(
                    base_node=base_node,
                    candidate=cand,
                    graph=road_graph
                )
                if risk:
                    _log.debug(f"      [Flow-Virtual] Rejected by geometry risk: {risk_reason}.")
                    continue
                valid_candidate.append(cand)
            try:
                fv_radius = max(30.0, max(c.get('distance_m', 0.0) for c in flow_virtual_candidates) + 20.0)
                fv_out_path = self._resolve_run_output_dir("06_debug_overlays")
                fv_overlay = self.generate_satellite_overlay(
                    fv_out_path,
                    road_graph,
                    base_node,
                    flow_virtual_candidates,
                    fv_radius,
                    mode,
                    filename_tag="flow_virtual"
                )
                flow_virtual_overlay_url = fv_overlay.get("preview_image_url")
            except Exception as e:
                print(f"      [Flow-Virtual] Overlay generation failed: {e}")
        elif use_flow_virtual_candidate and flow_meta.get("allow_flow_virtual", False):
            summary = synth_result.get("summary", {}) if isinstance(synth_result, dict) else {}
            skipped_counts = summary.get("skipped_counts", {}) or {}
            _log.debug(
                "      [Flow-Virtual] No synthetic candidate generated after reliability gate. "
                f"reliability={flow_meta.get('reliability', 'NONE')}, "
                f"top_conf={flow_meta.get('top_confidence', 0.0)}, "
                f"top_flow_count={flow_meta.get('top_flow_count', 0)}, "
                f"unique_traj={flow_meta.get('unique_traj_count', 0)}, "
                f"skipped={skipped_counts}"
            )

        auto_t_candidates = self._detect_t_junction_projection_candidates(
            base_node=base_node,
            road_graph=road_graph,
            existing_candidates=valid_candidate,
        )
        if auto_t_candidates:
            _log.debug(f"      [T-Junction Auto] Detected {len(auto_t_candidates)} high-confidence short landing(s).")
            existing_obj_ids = {id(c) for c in valid_candidate}
            for cand in auto_t_candidates:
                info = cand.get("virtual_link_info", {}) or {}
                _log.debug(
                    "        -> "
                    f"{base_node[0]:.6f},{base_node[1]:.6f} -> "
                    f"{cand['coordinates'][0]:.6f},{cand['coordinates'][1]:.6f} | "
                    f"gap={info.get('gap_m', cand.get('distance_m'))}m | "
                    f"extension_angle={info.get('extension_angle_deg')}° | "
                    f"perp_error={info.get('perpendicular_error_deg')}° | "
                    f"target_fid={info.get('target_fid')}"
                )
                if id(cand) not in existing_obj_ids:
                    valid_candidate.append(cand)
                    existing_obj_ids.add(id(cand))

        valid_candidate = self._dedupe_linear_corridor_candidates(valid_candidate, road_graph, base_node=base_node)
        topology_prefiltered = []
        topology_safe_candidates = []
        for cand in valid_candidate:
            topo_risk, topo_reason = self._candidate_has_pre_llm_topology_risk(
                base_node=base_node,
                candidate=cand,
                graph=road_graph,
            )
            if topo_risk:
                cand["pre_llm_topology_risk"] = True
                cand["pre_llm_topology_reason"] = topo_reason
                topology_prefiltered.append({
                    "coordinates": cand.get("coordinates"),
                    "candidate_origin": cand.get("candidate_origin", "real"),
                    "reason": topo_reason,
                })
                try:
                    _log.debug(
                        "      [Topo Prefilter] Dropped candidate "
                        f"{cand['coordinates'][0]:.6f},{cand['coordinates'][1]:.6f}: {topo_reason}"
                    )
                except Exception:
                    _log.debug(f"      [Topo Prefilter] Dropped candidate: {topo_reason}")
                continue
            topology_safe_candidates.append(cand)
        valid_candidate = topology_safe_candidates

        debug_out_path = self._resolve_run_output_dir("06_debug_overlays")
        debug_radius = 40.0
        try:
            if valid_candidate:
                debug_radius = max(30.0, max(c.get("distance_m", 0.0) for c in valid_candidate) + 20.0)
            elif flow_virtual_candidates:
                debug_radius = max(30.0, max(c.get("distance_m", 0.0) for c in flow_virtual_candidates) + 20.0)
        except Exception:
            debug_radius = 40.0

        traj_flow_debug_url = None
        if use_traj_flow:
            try:
                traj_flow_debug = self.visualize_flow_results_internally(
                    road_graph,
                    base_node,
                    dominant_flows,
                    debug_radius,
                    debug_out_path,
                    virtual_candidates=flow_virtual_candidates
                )
                if isinstance(traj_flow_debug, dict):
                    traj_flow_debug_url = traj_flow_debug.get("image_url")
            except Exception as e:
                print(f"      [Flow Debug] traj_flow generation failed: {e}")

        if not valid_candidate:
            if had_geometric_candidates:
                return {
                    "base_node": base_node,
                    "status": "no_candidate",
                    "reason": "All geometric and flow-virtual candidates were filtered out.",
                    "visual_evidence": None,
                    "clean_rsimage_url": None,
                    "traj_flow_visual_evidence": traj_flow_debug_url,
                    "flow_virtual_visual_evidence": flow_virtual_overlay_url,
                    "flow_meta": flow_meta,
                    "topology_prefiltered_candidates": topology_prefiltered
                }
            return {
                "base_node": base_node,
                "status": "no_candidate_exist",
                "explanation": {
                    "action": "No valid geometric or flow-virtual candidate remained after filtering."
                },
                "visual_evidence": None,
                "clean_rsimage_url": None,
                "traj_flow_visual_evidence": traj_flow_debug_url,
                "flow_virtual_visual_evidence": flow_virtual_overlay_url,
                "flow_meta": flow_meta,
                "topology_prefiltered_candidates": topology_prefiltered
            }

        # Keep option labels aligned with sequential IDs.
        for new_idx, cand in enumerate(valid_candidate):
            cand['id'] = new_idx
            cand.setdefault('candidate_origin', 'real')

        flow_reliability = str(flow_meta.get("reliability", "NONE")).upper()
        use_flow_numeric = use_traj_flow and flow_reliability != "NONE"
        for cand in valid_candidate:
            candidate_coor = cand['coordinates']
            rating = "NOT_USED (TRAJECTORY_DISABLED)"
            flow_diff = 999.0
            flow_percent = 0.0
            f_idx = -1
            if use_traj_flow:
                rating, flow_diff, flow_percent, f_idx = self.get_candidate_flow_alignment(
                    base_node, cand["coordinates"], dominant_flows
                )
            support_traj_ids = []
            if use_traj_flow and isinstance(dominant_flows, list) and 0 <= int(f_idx) < len(dominant_flows):
                support_traj_ids = dominant_flows[int(f_idx)].get("member_traj_ids", []) or []
            support_traj_ids = [int(tid) for tid in support_traj_ids[:800]]
            support_profile = {
                "risk_level": "NOT_USED",
                "risk_reason": "low_traj_reliability_mode",
                "decision_stage": "none",
                "lateral_median_abs_m": 0.0,
                "lateral_mean_signed_m": 0.0,
                "coverage_ratio_along_candidate": 0.0,
                "verified_support_ratio": 0.0,
                "nearby_traj_count": 0,
                "matched_flow_traj_count": 0
            }
            borrowed_risk = "NOT_USED"
            effective_flow_percent = float(flow_percent)
            support_thresholds = None
            if use_flow_numeric and support_traj_ids:
                support_thresholds = self._get_support_profile_thresholds()
                support_profile = self._analyze_candidate_support_profile(
                    base_node=base_node,
                    candidate_node=candidate_coor,
                    support_traj_ids=support_traj_ids,
                    lateral_gate_m=support_thresholds["lateral_gate_m"],
                    point_stride=support_thresholds["point_stride"],
                    max_points_per_traj=support_thresholds["max_points_per_traj"],
                    max_total_points=support_thresholds["max_total_points"],
                    min_region_support=support_thresholds["min_region_support"],
                    center_window_ratio=support_thresholds["center_window_ratio"],
                    lateral_median_gate=support_thresholds["lateral_median_gate"],
                    lateral_bias_gate=support_thresholds["lateral_bias_gate"],
                    directional_angle_gate_deg=support_thresholds["directional_angle_gate_deg"],
                    bin_size_m=support_thresholds["support_bin_size_m"],
                    min_support_trajs_for_risk=support_thresholds["min_support_trajs_for_risk"],
                    borrowed_verified_ratio_gate=support_thresholds["borrowed_verified_ratio_gate"],
                    min_coverage_ratio_for_risk=support_thresholds["min_coverage_ratio_for_risk"]
                )
                borrowed_risk = str(support_profile.get("risk_level", "LOW")).upper()
                if borrowed_risk == "HIGH":
                    effective_flow_percent = flow_percent * 0.25
                    rating = f"{rating} | SUPPORT_RISK_HIGH"
                elif borrowed_risk == "MEDIUM":
                    effective_flow_percent = flow_percent * 0.6
                    rating = f"{rating} | SUPPORT_RISK_MEDIUM"
                elif borrowed_risk == "INSUFFICIENT":
                    effective_flow_percent = flow_percent * 0.8
                    rating = f"{rating} | SUPPORT_INSUFFICIENT"
                elif borrowed_risk == "NOT_USED":
                    rating = f"{rating} | SUPPORT_RISK_NOT_USED"
            if not use_flow_numeric:
                # Withhold unreliable direction estimates.
                rating = "NOT_USED (LOW_TRAJ_RELIABILITY)"
                flow_diff = 999.0
                flow_percent = 0.0
                effective_flow_percent = 0.0
                f_idx = -1
                support_traj_ids = []
            turn_angle = self.get_geometric_turn_angle(f_node, base_node, candidate_coor)
            if turn_angle < 20:
                geo_eval = "STRAIGHT"
            elif turn_angle < 60:
                geo_eval = "SMOOTH CURVE"
            else:
                geo_eval = "SHARP TURN"
            trajectory_support_verdict, trajectory_support_reason = self._trajectory_support_verdict(
                support_profile=support_profile,
                borrowed_risk=borrowed_risk,
                use_flow_numeric=use_flow_numeric,
            )
            cand["report"] = {
                "turn_angle": f"{turn_angle}° ({geo_eval})",
                "flow_deviation": f"{flow_diff}°",
                "trajectory_support_verdict": trajectory_support_verdict,
                "trajectory_support_reason": trajectory_support_reason,
                "flow_support_ratio_effective": (
                    f"{round(effective_flow_percent, 1)}% of local traffic"
                    if use_flow_numeric else "N/A (LOW TRAJECTORY RELIABILITY)"
                ),
                "flow_borrowed_support_risk": borrowed_risk if use_flow_numeric else "NOT_USED",
                "flow_borrowed_support_reason": support_profile.get("risk_reason", "not_available"),
                "flow_support_coverage_ratio": float(support_profile.get("coverage_ratio_along_candidate", 0.0)),
                "flow_support_verified_ratio": float(support_profile.get("verified_support_ratio", 0.0)),
                "candidate_origin": cand.get("candidate_origin", "real"),
                "turn_angle_value": float(turn_angle),
                "flow_deviation_value": float(flow_diff),
                "flow_support_ratio_effective_value": float(effective_flow_percent),
                "flow_reliability": flow_meta.get("reliability", "NONE"),
                "flow_quality_note": flow_meta.get("quality_note", "No trajectory evidence available."),
                "flow_numeric_enabled": bool(use_flow_numeric),
                "flow_vector_count": int(flow_meta.get("flow_vector_count", 0)),
                "flow_unique_traj_count": int(flow_meta.get("unique_traj_count", 0)),
                "flow_support_nearby_traj_count": int(support_profile.get("nearby_traj_count", 0)),
                "flow_support_matched_traj_count": int(support_profile.get("matched_flow_traj_count", 0)),
            }
            if not use_traj_flow:
                cand["report"] = {
                    "turn_angle": f"{round(turn_angle, 1)} deg ({geo_eval})",
                    "candidate_origin": cand.get("candidate_origin", "real"),
                    "turn_angle_value": float(turn_angle),
                    "evidence": "rs_traj_naive" if use_traj else "rs_only",
                    "flow_numeric_enabled": False,
                }
            cand["support_traj_ids"] = support_traj_ids

        # Include the most distant candidate in the crop.
        max_dist = max([c['distance_m'] for c in valid_candidate])
        visual_radius = max(30.0, max_dist + 20.0)

        out_path = debug_out_path
        overlay = self.generate_satellite_overlay(out_path, road_graph, base_node, valid_candidate, visual_radius, mode)
        overlay_url = overlay["preview_image_url"]
        rs_url = overlay["clean_rsimage_url"]
        overlay_path = overlay.get("preview_image_path")
        rs_path_local = overlay.get("clean_rsimage_path")
        surface_check_overlay_url = overlay.get("surface_check_image_url")
        surface_check_overlay_path = overlay.get("surface_check_image_path")
        isolated_decision_option_urls = overlay.get("isolated_decision_option_urls", [])
        isolated_decision_option_paths = overlay.get("isolated_decision_option_paths", [])
        isolated_surface_option_urls = overlay.get("isolated_surface_option_urls", [])
        isolated_surface_option_paths = overlay.get("isolated_surface_option_paths", [])
        if overlay_path:
            _log.debug(f"      [Geometric Overlay] {overlay_path}")
        if surface_check_overlay_path:
            _log.debug(f"      [Surface Check Overlay] {surface_check_overlay_path}")
        if isolated_decision_option_paths:
            _log.debug(f"      [Isolated Decision Options] {len(isolated_decision_option_paths)} image(s)")
        if isolated_surface_option_paths:
            _log.debug(f"      [Isolated Surface Options] {len(isolated_surface_option_paths)} image(s)")
        traj_flow_overlay_url = traj_flow_debug_url

        auto_selected_candidates = [c for c in valid_candidate if c.get("auto_accept")]
        if auto_selected_candidates:
            _log.debug(
                "      [T-Junction Auto] Auto-accepted; visualization generated and "
                "vision LLM decision skipped."
            )
            selected_items = []
            auto_reason_parts = []
            selected_keys = set()
            for cand in auto_selected_candidates:
                key = coords_to_key(cand.get("coordinates"))
                if key in selected_keys:
                    continue
                selected_keys.add(key)
                info = cand.get("virtual_link_info", {}) or {}
                selected_items.append({
                    "id": cand.get("id", -1),
                    "coordinates": cand["coordinates"],
                    "visual_color": cand.get("visual_color", "green"),
                    "candidate_origin": cand.get("candidate_origin", "auto_t_junction_projection"),
                    "virtual_link_info": cand.get("virtual_link_info"),
                    "report": cand.get("report", {}),
                    "support_traj_ids": cand.get("support_traj_ids", [])
                })
                auto_reason_parts.append(
                    f"Auto T-junction projection accepted: target={cand['coordinates']}, "
                    f"gap={info.get('gap_m', cand.get('distance_m'))}m, "
                    f"extension_angle={info.get('extension_angle_deg')}deg, "
                    f"perpendicular_error={info.get('perpendicular_error_deg')}deg."
                )

            return {
                "base_node": base_node,
                "status": "success",
                "selected_candidates": selected_items,
                "reasoning": "\n".join(auto_reason_parts) if auto_reason_parts else "Auto T-junction projection accepted.",
                "vision_debug": {
                    "vision_status": "skipped_due_to_auto_t_junction",
                    "raw_chosen_ids_before_guard": [],
                    "chosen_ids_after_guard": [],
                    "auto_t_junction_selected_count": len(selected_items),
                    "surface_guard_filtered": False,
                    "surface_guard_note": "Vision LLM was skipped because a high-confidence T-junction projection was auto-accepted.",
                    "satellite_surface_checks": {},
                    "satellite_surface_raw": "",
                    "analysis_matrix": [],
                    "topology_prefiltered_candidates": topology_prefiltered
                },
                "visual_evidence": overlay_url,
                "visual_evidence_path": overlay_path,
                "surface_check_visual_evidence": surface_check_overlay_url,
                "surface_check_visual_evidence_path": surface_check_overlay_path,
                "clean_rsimage_url": rs_url,
                "clean_rsimage_path": rs_path_local,
                "traj_flow_visual_evidence": traj_flow_overlay_url,
                "flow_virtual_visual_evidence": flow_virtual_overlay_url,
                "flow_meta": flow_meta,
                "topology_prefiltered_candidates": topology_prefiltered
            }

        valid_candidate.sort(key=lambda x: x['distance_m'])
        nearest_cand = next((c for c in valid_candidate if c.get("candidate_origin") != "flow_virtual"), None)
        HARD_SNAP_THRESHOLD = 5.0
        SOFT_SNAP_THRESHOLD = 15.0
        SNAP_COMPETITION_MARGIN = 10.0

        def _is_existing_node_candidate(cand):
            if not cand:
                return False
            cand_pt = tuple(cand.get("coordinates", []))
            if len(cand_pt) < 2 or cand_pt not in road_graph.nodes():
                return False
            info = cand.get("virtual_link_info", {}) or {}
            if info.get("target_type") == "existing_node":
                return True
            if "split_edge_offset" not in info:
                return True
            try:
                offset = float(info.get("split_edge_offset"))
                return abs(offset - 0.0) < 1e-6 or abs(offset - 1.0) < 1e-6
            except Exception:
                return False

        for cand in valid_candidate:
            if cand is not nearest_cand and cand.get("soft_auto_snap"):
                cand.pop("soft_auto_snap", None)
        if nearest_cand and nearest_cand['distance_m'] <= SOFT_SNAP_THRESHOLD and _is_existing_node_candidate(nearest_cand):
            nearest_cand["soft_auto_snap"] = True
            nearest_cand.setdefault("auto_snap_distance_m", float(nearest_cand.get("distance_m", 0.0)))
            non_flow_sorted = [c for c in valid_candidate if c.get("candidate_origin") != "flow_virtual"]
            second_cand = non_flow_sorted[1] if len(non_flow_sorted) > 1 else None
            ambiguous_competition = (
                second_cand is not None
                and float(second_cand.get("distance_m", 999999.0))
                <= float(nearest_cand.get("distance_m", 0.0)) + SNAP_COMPETITION_MARGIN
            )
            hard_snap_allowed = (
                float(nearest_cand.get("distance_m", 999999.0)) <= HARD_SNAP_THRESHOLD
                and not ambiguous_competition
            )
            if not hard_snap_allowed:
                _log.debug(
                    "      [Auto-Snap] Soft candidate; continue normal evaluation "
                    f"(dist={nearest_cand['distance_m']:.1f}m, "
                    f"hard_threshold={HARD_SNAP_THRESHOLD:.1f}m, "
                    f"ambiguous_competition={ambiguous_competition})."
                )
            else:
                evidence_risk, evidence_reason = self._autosnap_has_evidence_risk(nearest_cand)
                if evidence_risk:
                    nearest_cand["auto_snap_evidence_risk"] = True
                    nearest_cand["auto_snap_evidence_risk_reason"] = evidence_reason
                    nearest_cand.setdefault("report", {})["auto_snap_evidence_risk"] = evidence_reason
                    _log.debug(f"      [Auto-Snap] Hard skipped due to evidence risk: {evidence_reason}.")
                else:
                    snap_risk, snap_reason = self._autosnap_has_geometry_risk(
                        base_node=base_node,
                        candidate=nearest_cand,
                        graph=road_graph
                    )
                    if not snap_risk:
                        _log.debug(f"      [Auto-Snap] Hard approved.")
                        geometric_selected = [{
                            "id": nearest_cand.get("id", 0),
                            "coordinates": nearest_cand["coordinates"],
                            "visual_color": "green",
                            "candidate_origin": nearest_cand.get("candidate_origin", "real"),
                            "virtual_link_info": nearest_cand.get("virtual_link_info"),
                            "report": nearest_cand.get("report", {}),
                            "support_traj_ids": nearest_cand.get("support_traj_ids", [])
                        }]
                        return {
                            "base_node": base_node,
                            "status": "success",
                            "selected_candidates": geometric_selected,
                            "reasoning": f"Geometric hard Auto-Snap: Dist={nearest_cand['distance_m']:.1f}m.",
                            "visual_evidence": overlay_url,
                            "visual_evidence_path": overlay_path,
                            "surface_check_visual_evidence": surface_check_overlay_url,
                            "surface_check_visual_evidence_path": surface_check_overlay_path,
                            "clean_rsimage_url": rs_url,
                            "clean_rsimage_path": rs_path_local,
                            "traj_flow_visual_evidence": traj_flow_overlay_url,
                            "flow_virtual_visual_evidence": flow_virtual_overlay_url,
                            "flow_meta": flow_meta,
                            "topology_prefiltered_candidates": topology_prefiltered
                        }
                    _log.debug(f"      [Auto-Snap] Skipped due to geometry risk: {snap_reason}.")
        elif nearest_cand and nearest_cand['distance_m'] <= SOFT_SNAP_THRESHOLD:
            _log.debug(
                "      [Auto-Snap] Soft range but nearest candidate is not an existing road node; "
                "it will be evaluated by vision/trajectory evidence."
            )

        # Only this continuation may run in a worker; all spatial queries and plotting are complete.
        def finish_decision():
            vision_extra_rules = extra_rules
            if base_type == "near_miss_endpoint":
                near_miss_rules = [
                    "Base type is near_miss_endpoint. Your job is to judge whether a connection is actually warranted, not to force recovery.",
                    "For near_miss_endpoint, you MAY return no selection with chosen_ids=[] when the evidence is not convincing enough after evaluating the indicators.",
                    "Do NOT force a choice for near_miss_endpoint when candidates are only relatively better than each other but still globally non-decisive.",
                ]
                if use_traj_flow:
                    near_miss_rules.append(
                        "For near_miss_endpoint, treat large flow_deviation as a primary warning signal. If multiple nearby candidates all remain dubious after indicator review, return chosen_ids=[] instead of picking the least-bad option."
                    )
                elif use_traj:
                    near_miss_rules.append(
                        "For near_miss_endpoint in T_naive mode, use only the right-panel raw GPS heatmap as visual context. Do not infer flow_deviation, support verdicts, or structured trajectory reliability."
                    )
                else:
                    near_miss_rules.append(
                        "For near_miss_endpoint in RS-only mode, rely only on satellite surface evidence, visible road structure, and geometry/topology plausibility. Do not infer trajectory or flow evidence."
                    )
                if isinstance(vision_extra_rules, list):
                    vision_extra_rules = list(vision_extra_rules) + near_miss_rules
                elif vision_extra_rules:
                    vision_extra_rules = [str(vision_extra_rules)] + near_miss_rules
                else:
                    vision_extra_rules = near_miss_rules
            vision_decision = choose_candidate_in_image(
                base_node=base_node,
                candidates=valid_candidate,
                vision_llm=vision_llm,
                overlay_url=overlay_url,
                rs_url=rs_url,
                extra_rules=vision_extra_rules,
                flow_context=flow_meta,
                mode=mode,
                surface_overlay_url=surface_check_overlay_url,
                isolated_option_urls=isolated_decision_option_urls,
                isolated_option_paths=isolated_decision_option_paths,
                surface_isolated_option_urls=isolated_surface_option_urls,
                surface_isolated_option_paths=isolated_surface_option_paths,
                paired_montage_path=overlay_path if overlay.get("has_trajectory_panel") else None,
            )
            chosen_ids = vision_decision.get("chosen_ids", [])
            deduped_ids = self._dedupe_similar_selected_candidates(chosen_ids, valid_candidate, base_node=base_node)
            if deduped_ids != chosen_ids:
                _log.debug(
                    "      [Representative Guard] Similar selected candidates were merged "
                    f"from {chosen_ids} to {deduped_ids}."
                )
                chosen_ids = deduped_ids
            auto_selected_candidates = [c for c in valid_candidate if c.get("auto_accept")]
            if chosen_ids or auto_selected_candidates:
                selected_items = []
                for cid in chosen_ids:
                    try:
                        # Match IDs by value rather than list position.
                        # The model may return numeric IDs as strings.
                        idx = int(cid)
                        target_data = next((c for c in valid_candidate if c['id'] == idx), None)
                        if target_data is None:
                            continue

                        selected_items.append({
                            "id": idx,
                            "coordinates": target_data["coordinates"],
                            "visual_color": target_data.get("visual_color", "cyan"),
                            "candidate_origin": target_data.get("candidate_origin", "real"),
                            "virtual_link_info": target_data.get("virtual_link_info"),
                            "report": target_data.get("report", {}),
                            "support_traj_ids": target_data.get("support_traj_ids", [])
                        })
                    except (ValueError, IndexError, KeyError):
                        print(f"[Warning] Skipping invalid candidate ID {cid}.")
                        continue

                selected_keys = {
                    coords_to_key(item.get("coordinates"))
                    for item in selected_items
                    if item.get("coordinates")
                }
                auto_reason_parts = []
                for cand in auto_selected_candidates:
                    key = coords_to_key(cand.get("coordinates"))
                    if key in selected_keys:
                        continue
                    selected_items.append({
                        "id": cand.get("id", -1),
                        "coordinates": cand["coordinates"],
                        "visual_color": cand.get("visual_color", "green"),
                        "candidate_origin": cand.get("candidate_origin", "auto_t_junction_projection"),
                        "virtual_link_info": cand.get("virtual_link_info"),
                        "report": cand.get("report", {}),
                        "support_traj_ids": cand.get("support_traj_ids", [])
                    })
                    selected_keys.add(key)
                    info = cand.get("virtual_link_info", {}) or {}
                    auto_reason_parts.append(
                        f"Auto T-junction projection accepted: target={cand['coordinates']}, "
                        f"gap={info.get('gap_m', cand.get('distance_m'))}m, "
                        f"extension_angle={info.get('extension_angle_deg')}°, "
                        f"perpendicular_error={info.get('perpendicular_error_deg')}°."
                    )

                if selected_items:
                    reasoning_parts = []
                    if auto_reason_parts:
                        reasoning_parts.extend(auto_reason_parts)
                    if vision_decision.get("reason"):
                        reasoning_parts.append(vision_decision.get("reason"))
                    return {
                        "base_node": base_node,
                        "status": "success",
                        "selected_candidates": selected_items,
                        "reasoning": "\n".join(reasoning_parts) if reasoning_parts else "Auto/vision selected candidates.",
                        "vision_debug": {
                            "vision_status": vision_decision.get("status"),
                            "raw_chosen_ids_before_guard": vision_decision.get("raw_chosen_ids_before_guard", []),
                            "chosen_ids_after_guard": vision_decision.get("chosen_ids_after_guard", chosen_ids),
                            "auto_t_junction_selected_count": len(auto_selected_candidates),
                            "surface_guard_filtered": vision_decision.get("surface_guard_filtered", False),
                            "surface_guard_note": vision_decision.get("surface_guard_note", ""),
                            "vision_decision_mode": vision_decision.get("vision_decision_mode", "montage"),
                            "isolated_option_paths": vision_decision.get("isolated_option_paths", []),
                            "surface_isolated_option_paths": vision_decision.get("surface_isolated_option_paths", []),
                            "satellite_surface_checks": vision_decision.get("satellite_surface_checks", {}),
                            "satellite_surface_raw": vision_decision.get("satellite_surface_raw", ""),
                            "analysis_matrix": vision_decision.get("analysis_matrix", []),
                            "topology_prefiltered_candidates": topology_prefiltered
                        },
                        "visual_evidence": vision_decision.get("preview_image_url", "local_path_only"),
                        "visual_evidence_path": overlay_path,
                        "surface_check_visual_evidence": surface_check_overlay_url,
                        "surface_check_visual_evidence_path": surface_check_overlay_path,
                        "isolated_decision_option_paths": isolated_decision_option_paths,
                        "isolated_surface_option_paths": isolated_surface_option_paths,
                        "clean_rsimage_url": rs_url,
                        "clean_rsimage_path": rs_path_local,
                        "traj_flow_visual_evidence": traj_flow_overlay_url,
                        "flow_virtual_visual_evidence": flow_virtual_overlay_url,
                        "flow_meta": flow_meta,
                        "topology_prefiltered_candidates": topology_prefiltered
                    }

            return {
                "base_node": base_node,
                "status": "rejected_by_vision",
                "reasoning": vision_decision.get("reason", "No valid connection selected by Agent."),
                "vision_debug": {
                    "vision_status": vision_decision.get("status"),
                    "raw_chosen_ids_before_guard": vision_decision.get("raw_chosen_ids_before_guard", []),
                    "chosen_ids_after_guard": vision_decision.get("chosen_ids_after_guard", chosen_ids),
                    "surface_guard_filtered": vision_decision.get("surface_guard_filtered", False),
                    "surface_guard_note": vision_decision.get("surface_guard_note", ""),
                    "vision_decision_mode": vision_decision.get("vision_decision_mode", "montage"),
                    "isolated_option_paths": vision_decision.get("isolated_option_paths", []),
                    "surface_isolated_option_paths": vision_decision.get("surface_isolated_option_paths", []),
                    "satellite_surface_checks": vision_decision.get("satellite_surface_checks", {}),
                    "satellite_surface_raw": vision_decision.get("satellite_surface_raw", ""),
                    "analysis_matrix": vision_decision.get("analysis_matrix", []),
                    "topology_prefiltered_candidates": topology_prefiltered
                },
                "visual_evidence": vision_decision.get("preview_image_url", "local_path_only"),
                "visual_evidence_path": overlay_path,
                "surface_check_visual_evidence": surface_check_overlay_url,
                "surface_check_visual_evidence_path": surface_check_overlay_path,
                "isolated_decision_option_paths": isolated_decision_option_paths,
                "isolated_surface_option_paths": isolated_surface_option_paths,
                "clean_rsimage_url": rs_url,
                "clean_rsimage_path": rs_path_local,
                "traj_flow_visual_evidence": traj_flow_overlay_url,
                "flow_virtual_visual_evidence": flow_virtual_overlay_url,
                "flow_meta": flow_meta,
                "topology_prefiltered_candidates": topology_prefiltered
            }

        return finish_decision if defer_decision else finish_decision()

    def process_single_candidate_node_feature_and_decision(self, vision_llm, text_llm, road_graph, link_generator, base_node,
                                      extra_rules_text, mode, excluded_targets=[]):
        """Separate visual feature extraction from the text decision for one candidate set."""
        base_node = tuple(base_node)

        if road_graph is None: return {"error": "road_graph 尚未初始化"}
        if base_node not in road_graph.nodes(): return {"error": f"基准节点 {base_node} 不在路网中"}

        virtual_links = self.get_virtual_links_for_base_node(base_node, road_graph, link_generator)
        if len(virtual_links) == 0:
            return {"base_node": base_node, "status": "no_candidate_exist", "explanation": "无几何候选节点"}

        candidates = self.convert_virtual_links_to_candidates(base_node, virtual_links, road_graph)

        valid_candidate = []
        for candidate in candidates:
            candidate_coor = candidate['coordinates']
            is_excluded = False
            for ex_point in excluded_targets:
                dist = ((candidate_coor[0] - ex_point[0]) ** 2 + (candidate_coor[1] - ex_point[1]) ** 2) ** 0.5
                if dist < 0.00001:
                    is_excluded = True
                    break
            if not is_excluded:
                valid_candidate.append(candidate)

        if not valid_candidate:
            return {"status": "no_candidate", "reason": "All candidates excluded."}

        valid_candidate = self._dedupe_linear_corridor_candidates(valid_candidate, road_graph, base_node=base_node)
        if not valid_candidate:
            return {"status": "no_candidate", "reason": "All candidates were removed as linear-corridor duplicates."}

        for new_idx, cand in enumerate(valid_candidate):
            cand['id'] = new_idx

        max_dist = max([c['distance_m'] for c in valid_candidate])
        visual_radius = max(30.0, max_dist + 20.0)

        out_path = self._resolve_run_output_dir("06_debug_overlays")
        overlay = self.generate_satellite_overlay(out_path, road_graph, base_node, valid_candidate, visual_radius,
                                                      mode)
        overlay_url = overlay["preview_image_url"]

        valid_candidate.sort(key=lambda x: x['distance_m'])
        nearest_cand = valid_candidate[0]
        HARD_SNAP_THRESHOLD = 5.0
        SOFT_SNAP_THRESHOLD = 15.0
        SNAP_COMPETITION_MARGIN = 10.0

        def _is_existing_node_candidate(cand):
            if not cand:
                return False
            cand_pt = tuple(cand.get("coordinates", []))
            if len(cand_pt) < 2 or cand_pt not in road_graph.nodes():
                return False
            info = cand.get("virtual_link_info", {}) or {}
            if info.get("target_type") == "existing_node":
                return True
            if "split_edge_offset" not in info:
                return True
            try:
                offset = float(info.get("split_edge_offset"))
                return abs(offset - 0.0) < 1e-6 or abs(offset - 1.0) < 1e-6
            except Exception:
                return False

        if nearest_cand['distance_m'] <= SOFT_SNAP_THRESHOLD and _is_existing_node_candidate(nearest_cand):
            nearest_cand["soft_auto_snap"] = True
            nearest_cand.setdefault("auto_snap_distance_m", float(nearest_cand.get("distance_m", 0.0)))
            second_cand = valid_candidate[1] if len(valid_candidate) > 1 else None
            ambiguous_competition = (
                second_cand is not None
                and float(second_cand.get("distance_m", 999999.0))
                <= float(nearest_cand.get("distance_m", 0.0)) + SNAP_COMPETITION_MARGIN
            )
            if nearest_cand['distance_m'] <= HARD_SNAP_THRESHOLD and not ambiguous_competition:
                _log.debug(f"      [Auto-Snap] Hard approved: distance {nearest_cand['distance_m']:.2f}m.")
                return {
                    "base_node": base_node,
                    "status": "success",
                    "best_candidate": {
                        "id": nearest_cand.get("id", 0),
                        "coordinates": nearest_cand["coordinates"],
                        "visual_color": "green"
                    },
                    "reasoning": f"Geometric hard Auto-Snap (<{HARD_SNAP_THRESHOLD:.0f}m). Approved based on very short proximity.",
                    "visual_evidence": overlay_url
                }
            _log.debug(
                "      [Auto-Snap] Soft candidate; continue normal evaluation "
                f"(dist={nearest_cand['distance_m']:.1f}m, "
                f"hard_threshold={HARD_SNAP_THRESHOLD:.1f}m, "
                f"ambiguous_competition={ambiguous_competition})."
            )
        elif nearest_cand['distance_m'] <= SOFT_SNAP_THRESHOLD:
            _log.debug(
                "      [Auto-Snap] Soft range but nearest candidate is not an existing road node; "
                "it will be evaluated by vision/trajectory evidence."
            )

        # =================================================================
        # =================================================================

        # Extract visual evidence before requesting the text decision.
        features_json_str = extract_features_from_image(
            base_node, valid_candidate, vision_llm, overlay_url
        )

        chosen_id, reason = decide_best_from_features(
            base_node, text_llm, features_json_str, extra_rules_text
        )

        if chosen_id is not None:
            return {
                "base_node": base_node,
                "status": "success",
                "best_candidate": {
                    "id": chosen_id,
                    "coordinates": valid_candidate[int(chosen_id)]["coordinates"],
                    "visual_color": "orange"
                },
                "reasoning": f"[Extracted Features]: {features_json_str}\n[Decision Logic]: {reason}",
                "visual_evidence": overlay_url
            }
        else:
            return {
                "base_node": base_node,
                "status": "rejected_by_vision",
                "reasoning": reason,
                "visual_evidence": overlay_url
            }

    def _point_projection_on_segment_m(self, point, seg_start, seg_end):
        base = point
        px, py = self._lonlat_to_local_xy_m(point, base)
        ax, ay = self._lonlat_to_local_xy_m(seg_start, base)
        bx, by = self._lonlat_to_local_xy_m(seg_end, base)
        vx = bx - ax
        vy = by - ay
        denom = vx * vx + vy * vy
        if denom <= 1e-9:
            return None
        t = ((px - ax) * vx + (py - ay) * vy) / denom
        proj_x = ax + t * vx
        proj_y = ay + t * vy
        dist = math.sqrt((px - proj_x) ** 2 + (py - proj_y) ** 2)
        return float(t), float(dist)

    def _find_edge_split_location_for_point(self, point, tolerance_m=0.35, endpoint_tol_m=0.35):
        if self.env.vector_map is None or len(self.env.vector_map) == 0:
            return None

        best = None
        for row_idx, row in self.env.vector_map.iterrows():
            geom = row.geometry
            if geom is None or geom.is_empty or geom.geom_type != "LineString":
                continue
            coords = [tuple(c) for c in geom.coords]
            if len(coords) < 2:
                continue
            for seg_idx in range(len(coords) - 1):
                start = coords[seg_idx]
                end = coords[seg_idx + 1]
                projection = self._point_projection_on_segment_m(point, start, end)
                if projection is None:
                    continue
                t, dist_m = projection
                if dist_m > float(tolerance_m):
                    continue
                seg_len_m = self._point_distance_m(start, end)
                if t * seg_len_m <= float(endpoint_tol_m):
                    continue
                if (1.0 - t) * seg_len_m <= float(endpoint_tol_m):
                    continue
                if best is None or dist_m < best["distance_m"]:
                    best = {
                        "row_idx": row_idx,
                        "segment_idx": seg_idx,
                        "distance_m": float(dist_m),
                    }
        return best

    def _split_existing_edge_at_point(self, point, tolerance_m=0.35):
        point = (round(float(point[0]), 12), round(float(point[1]), 12))
        if self.env.road_graph is not None and point in self.env.road_graph.nodes():
            return False

        split = self._find_edge_split_location_for_point(point, tolerance_m=tolerance_m)
        if split is None:
            return False

        row_idx = split["row_idx"]
        seg_idx = split["segment_idx"]
        row = self.env.vector_map.loc[row_idx].copy()
        coords = [tuple(c) for c in row.geometry.coords]
        if point in coords:
            return False

        first_coords = coords[:seg_idx + 1] + [point]
        second_coords = [point] + coords[seg_idx + 1:]
        if len(first_coords) < 2 or len(second_coords) < 2:
            return False

        self.env.vector_map.at[row_idx, "geometry"] = LineString(first_coords)
        second_row = row.copy()
        second_row["geometry"] = LineString(second_coords)
        second_idx = self._next_vector_map_index()
        self.env.vector_map = pd.concat(
            [
                self.env.vector_map,
                gpd.GeoDataFrame([second_row], index=[second_idx], crs=self.env.vector_map.crs),
            ],
            ignore_index=False,
        )
        self.env.road_graph = self.env._build_topology_graph(self.env.vector_map)
        _log.debug(
            "[Connect] Split existing road edge at generated junction: "
            f"{point[0]:.12f},{point[1]:.12f}"
        )
        return True

    def _coerce_target_segment(self, target_segment_info):
        if not isinstance(target_segment_info, dict):
            return None
        info = target_segment_info.get("virtual_link_info") if isinstance(target_segment_info.get("virtual_link_info"), dict) else target_segment_info
        target_segment = info.get("target_segment") if isinstance(info, dict) else None
        if not isinstance(target_segment, (list, tuple)) or len(target_segment) != 2:
            return None
        try:
            start = target_segment[0]
            end = target_segment[1]
            if len(start) < 2 or len(end) < 2:
                return None
            return (
                (float(start[0]), float(start[1])),
                (float(end[0]), float(end[1])),
            )
        except Exception:
            return None

    def _project_point_to_segment_lonlat(self, point, seg_start, seg_end):
        cos_lat = max(abs(math.cos(math.radians(point[1]))), 1e-6)
        ax, ay = self._lonlat_to_local_xy_m(seg_start, point, cos_lat=cos_lat)
        bx, by = self._lonlat_to_local_xy_m(seg_end, point, cos_lat=cos_lat)
        vx = bx - ax
        vy = by - ay
        denom = vx * vx + vy * vy
        if denom <= 1e-9:
            return None
        t = ((0.0 - ax) * vx + (0.0 - ay) * vy) / denom
        t = max(0.0, min(1.0, float(t)))
        qx = ax + t * vx
        qy = ay + t * vy
        dist_m = math.sqrt(qx * qx + qy * qy)
        snapped = self._local_xy_m_to_lonlat(qx, qy, point, cos_lat=cos_lat)
        return (round(float(snapped[0]), 12), round(float(snapped[1]), 12)), float(t), float(dist_m)

    def _split_vector_map_edge_at_point(self, row_idx, seg_idx, point, log_label="generated junction"):
        point = (round(float(point[0]), 12), round(float(point[1]), 12))
        row = self.env.vector_map.loc[row_idx].copy()
        coords = [tuple(c) for c in row.geometry.coords]
        if point in coords:
            return False

        first_coords = coords[:seg_idx + 1] + [point]
        second_coords = [point] + coords[seg_idx + 1:]
        if len(first_coords) < 2 or len(second_coords) < 2:
            return False

        self.env.vector_map.at[row_idx, "geometry"] = LineString(first_coords)
        second_row = row.copy()
        second_row["geometry"] = LineString(second_coords)
        second_idx = self._next_vector_map_index()
        self.env.vector_map = pd.concat(
            [
                self.env.vector_map,
                gpd.GeoDataFrame([second_row], index=[second_idx], crs=self.env.vector_map.crs),
            ],
            ignore_index=False,
        )
        self.env.road_graph = self.env._build_topology_graph(self.env.vector_map)
        _log.debug(
            f"[Connect] Split existing road edge at {log_label}: "
            f"{point[0]:.12f},{point[1]:.12f}"
        )
        return True

    def _split_existing_edge_with_target_segment_info(
        self,
        point,
        target_segment_info,
        tolerance_m=2.0,
        segment_match_tolerance_m=2.0,
        endpoint_tol_m=0.35,
    ):
        point = (round(float(point[0]), 12), round(float(point[1]), 12))
        if self.env.road_graph is not None and point in self.env.road_graph.nodes():
            return point
        if self.env.vector_map is None or len(self.env.vector_map) == 0:
            return None

        target_segment = self._coerce_target_segment(target_segment_info)
        if target_segment is None:
            return None
        hint_start, hint_end = target_segment

        best = None
        for row_idx, row in self.env.vector_map.iterrows():
            geom = row.geometry
            if geom is None or geom.is_empty or geom.geom_type != "LineString":
                continue
            coords = [tuple(c) for c in geom.coords]
            if len(coords) < 2:
                continue
            for seg_idx in range(len(coords) - 1):
                start = coords[seg_idx]
                end = coords[seg_idx + 1]
                forward_score = self._point_distance_m(start, hint_start) + self._point_distance_m(end, hint_end)
                reverse_score = self._point_distance_m(start, hint_end) + self._point_distance_m(end, hint_start)
                segment_score = min(forward_score, reverse_score)
                if segment_score > float(segment_match_tolerance_m) * 2.0:
                    continue
                projection = self._project_point_to_segment_lonlat(point, start, end)
                if projection is None:
                    continue
                snapped, t, dist_m = projection
                if dist_m > float(tolerance_m):
                    continue
                if best is None or (segment_score, dist_m) < (best["segment_score"], best["distance_m"]):
                    best = {
                        "row_idx": row_idx,
                        "segment_idx": seg_idx,
                        "start": start,
                        "end": end,
                        "snapped": snapped,
                        "t": t,
                        "distance_m": float(dist_m),
                        "segment_score": float(segment_score),
                    }

        if best is None:
            return None

        seg_len_m = self._point_distance_m(best["start"], best["end"])
        if best["t"] * seg_len_m <= float(endpoint_tol_m):
            return (round(float(best["start"][0]), 12), round(float(best["start"][1]), 12))
        if (1.0 - best["t"]) * seg_len_m <= float(endpoint_tol_m):
            return (round(float(best["end"][0]), 12), round(float(best["end"][1]), 12))

        snapped = best["snapped"]
        if self.env.road_graph is not None and snapped in self.env.road_graph.nodes():
            return snapped
        ok = self._split_vector_map_edge_at_point(
            best["row_idx"],
            best["segment_idx"],
            snapped,
            log_label="hinted target segment",
        )
        return snapped if ok else None
    def _next_vector_map_index(self):
        if self.env.vector_map is None or len(self.env.vector_map.index) == 0:
            return 0
        numeric_indices = []
        for idx in self.env.vector_map.index:
            try:
                numeric_indices.append(int(idx))
            except (TypeError, ValueError):
                continue
        if numeric_indices:
            return max(numeric_indices) + 1
        return len(self.env.vector_map.index)

    def _next_road_graph_eid(self):
        edge_idx = getattr(self.env.road_graph, "edge_idx", None)
        if isinstance(edge_idx, dict) and edge_idx:
            return max(int(eid) for eid in edge_idx.keys()) + 1
        eids = [
            int(eid)
            for _, _, eid in self.env.road_graph.edges.data(data="eid")
            if eid is not None
        ]
        return (max(eids) + 1) if eids else 0

    def _ensure_road_graph_node(self, node):
        if node not in self.env.road_graph.nodes:
            self.env.road_graph.add_node(node, pt=SPoint(node[1], node[0]))
        elif "pt" not in self.env.road_graph.nodes[node]:
            self.env.road_graph.nodes[node]["pt"] = SPoint(node[1], node[0])

    def execute_single_connection(self, base_node, target_node, allow_off_graph_base=False, target_segment_info=None, use_target_segment_hint=False):
        """Execute one accepted connection and keep graph/vector_map topology synchronized."""
        base_node = (round(float(base_node[0]), 12), round(float(base_node[1]), 12))
        target_node = (round(float(target_node[0]), 12), round(float(target_node[1]), 12))

        target_segment_info = target_segment_info or {}

        self._split_existing_edge_at_point(base_node)
        hinted_target_node = None
        if use_target_segment_hint:
            hinted_target_node = self._split_existing_edge_with_target_segment_info(target_node, target_segment_info)
        if hinted_target_node is not None:
            target_node = hinted_target_node
        else:
            self._split_existing_edge_at_point(target_node)

        if base_node not in self.env.road_graph.nodes:
            if allow_off_graph_base:
                _log.debug(
                    "[Connect] Base node is off-graph; inserting trajectory seed point as new graph node: "
                    f"{base_node[0]:.12f},{base_node[1]:.12f}"
                )
                self._ensure_road_graph_node(base_node)
            else:
                raise ValueError("Base node not found in graph")

        if target_node not in self.env.road_graph.nodes:
            hinted_target_node = None
            if use_target_segment_hint:
                hinted_target_node = self._split_existing_edge_with_target_segment_info(
                    target_node,
                    target_segment_info,
                    tolerance_m=2.0,
                    segment_match_tolerance_m=2.0,
                )
            if hinted_target_node is not None:
                target_node = hinted_target_node
            else:
                self._split_existing_edge_at_point(target_node, tolerance_m=1.5)

        if target_node not in self.env.road_graph.nodes:
            _log.debug(
                "[Connect] Target node is off-graph after split attempt; inserting as new graph node: "
                f"{target_node[0]:.12f},{target_node[1]:.12f}"
            )
            self._ensure_road_graph_node(target_node)

        if base_node not in self.env.road_graph.nodes:
            raise ValueError("Base node not found in graph")

        new_line = LineString([base_node, target_node])
        dist = new_line.length

        new_fid = self._next_vector_map_index()
        new_eid = self._next_road_graph_eid()
        new_row = {
            "geometry": new_line,
            "type": "optimized",
            "id": "new_connection"
        }

        new_df = gpd.GeoDataFrame([new_row], index=[new_fid], crs=self.env.vector_map.crs)
        self.env.vector_map = pd.concat([self.env.vector_map, new_df], ignore_index=False)

        self._ensure_road_graph_node(base_node)
        self._ensure_road_graph_node(target_node)
        self.env.road_graph.add_edge(
            base_node,
            target_node,
            eid=new_eid,
            fid=new_fid,
            geometry=new_line,
            coords=[SPoint(base_node[1], base_node[0]), SPoint(target_node[1], target_node[0])],
            length=dist,
            type="optimized"
        )

        _log.debug(f"[Connect] Edge added: FID={new_fid}, Nodes={base_node}->{target_node}")

        return "Edge added"

    def _setup_base_plot(self, ax, local_img, transparent_local_traj_img, extent, road_graph, base_node):
        """Draw the background network, imagery and seed marker."""
        if local_img:
            ax.imshow(local_img, extent=extent, alpha=1.0, zorder=1)
        if transparent_local_traj_img:
            ax.imshow(transparent_local_traj_img, extent=extent,  zorder=2, interpolation='bicubic')
        lon_b, lat_b = base_node
        ax.plot(lon_b, lat_b, 'o', color='yellow', markersize=8, markeredgecolor='black', zorder=10)

        try:
            # Pad the query to avoid clipping roads at plot boundaries.
            query_mbr = MBR(extent[2], extent[0], extent[3], extent[1])
            nearby_edge_keys = road_graph.range_query(query_mbr)
            for u, v in nearby_edge_keys:
                data = road_graph[u][v]
                if 'geometry' in data:
                    try:
                        xs, ys = data['geometry'].xy
                        ax.plot(xs, ys, color='black', linewidth=3, alpha=1.0, zorder=3)
                    except:
                        pass
                else:
                    ax.plot([u[0], v[0]], [u[1], v[1]], color='black', linewidth=3, alpha=1.0, zorder=3)
        except:
            pass

        ax.set_xlim(extent[0], extent[1])
        ax.set_ylim(extent[2], extent[3])
        ax.axis('off')

    def _render_overlaid_mode(self, local_img, local_traj_img, extent, road_graph, base_node, candidates):
        """Render all candidate links on a single overlay."""
        fig, ax = plt.subplots(figsize=(8, 8))

        self._setup_base_plot(ax, local_img, local_traj_img, extent, road_graph, base_node)

        lon_b, lat_b = base_node
        colors = ['cyan', 'red', 'lime', 'magenta', 'orange', 'white', 'pink']

        for i, cand in enumerate(candidates):
            lon_c, lat_c = cand['coordinates']
            color = colors[i % len(colors)]
            cand['visual_color'] = color
            cand['visual_label'] = f"ID {cand['id']}"

            ax.plot([lon_b, lon_c], [lat_b, lat_c], color=color, linewidth=2, linestyle='-', alpha=0.8, zorder=5)
            ax.plot(lon_c, lat_c, 'o', color=color, markersize=4, zorder=5)

            mid_x, mid_y = (lon_b + lon_c) / 2, (lat_b + lat_c) / 2
            txt = ax.text(mid_x, mid_y, str(cand['id']), color=color, fontsize=12, fontweight='bold', zorder=15)
            txt.set_path_effects([PathEffects.withStroke(linewidth=3, foreground='black')])

        buf = io.BytesIO()
        plt.savefig(buf, format='png', dpi=260, bbox_inches="tight", pad_inches=0)
        plt.close(fig)
        buf.seek(0)
        return Image.open(buf)

    def _render_montage_mode(self, local_img, local_traj_img, extent, road_graph, base_node, candidates):
        """Render a labelled card for each candidate, pairing the satellite and trajectory views when available."""
        sub_images = []
        lon_b, lat_b = base_node

        for i, cand in enumerate(candidates):
            if local_traj_img:
                fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 7), gridspec_kw={'wspace': 0.02})
            else:
                fig, ax1 = plt.subplots(1, 1, figsize=(7, 7))
                ax2 = None

            label_char = chr(65 + i)
            cand['visual_label'] = f"Option {label_char}"
            unified_color = '#FF4500'  # OrangeRed

            if local_img:
                ax1.imshow(local_img, extent=extent, alpha=1.0)
            self._draw_vectors_on_ax(ax1, extent, road_graph, base_node, cand, unified_color)

            ax1.text(0.02, 0.98, "Satellite", transform=ax1.transAxes,
                     fontsize=14, color='white', backgroundcolor='black',
                     verticalalignment='top', fontweight='bold')
            ax1.axis('off')

            if ax2 is not None:
                ax2.imshow(local_traj_img, extent=extent, alpha=1.0)
                self._draw_vectors_on_ax(ax2, extent, road_graph, base_node, cand, unified_color)
                ax2.text(0.02, 0.98, "GPS Traces", transform=ax2.transAxes,
                         fontsize=14, color='white', backgroundcolor='blue',
                         verticalalignment='top', fontweight='bold')
                ax2.axis('off')

            # Use the same geographic extent for both panels.
            ax1.set_xlim(extent[0], extent[1])
            ax1.set_ylim(extent[2], extent[3])
            if ax2 is not None:
                ax2.set_xlim(extent[0], extent[1])
                ax2.set_ylim(extent[2], extent[3])

            buf = io.BytesIO()
            plt.savefig(buf, format='png', dpi=240, bbox_inches="tight", pad_inches=0)
            plt.close(fig)
            buf.seek(0)
            raw_sub_img = Image.open(buf)
            # Keep header and margin sizes consistent with the panel splitter.
            w, h = raw_sub_img.size
            header_h = 60
            card = Image.new('RGB', (w, h + header_h), color='black')
            card.paste(raw_sub_img, (0, header_h))
            draw = ImageDraw.Draw(card)
            try:
                font = ImageFont.truetype("arialbd.ttf", 45)
            except:
                font = ImageFont.load_default()
            draw.text((20, 5), f"OPTION {label_char}", fill="white", font=font)
            sub_images.append(card)
        count = len(sub_images)
        if count == 0:
            return None

        w, h = sub_images[0].size
        cols = 1 if count <= 2 else 2  # Limit each row to two columns.
        rows = math.ceil(count / cols)
        margin = 40

        grid_w = cols * w + (cols + 1) * margin
        grid_h = rows * h + (rows + 1) * margin
        grid = Image.new('RGB', (grid_w, grid_h), color='white')

        for idx, img in enumerate(sub_images):
            r = idx // cols
            c = idx % cols
            x_offset = margin + c * (w + margin)
            y_offset = margin + r * (h + margin)
            grid.paste(img, (x_offset, y_offset))
            draw = ImageDraw.Draw(grid)
            draw.rectangle([x_offset - 3, y_offset - 3, x_offset + w + 2, y_offset + h + 2], outline="black", width=6)
        return grid

    def _render_surface_check_montage_mode(self, local_img, extent, base_node, candidates):
        """
        Satellite-only montage for the first-stage surface checker.
        This omits black road-network overlays, lime incoming-road context, and
        GPS panels so the model judges only the satellite texture under each
        candidate segment.
        """
        sub_images = []
        lon_b, lat_b = base_node
        unified_color = '#FF4500'

        for i, cand in enumerate(candidates):
            label_char = chr(65 + i)
            fig, ax = plt.subplots(figsize=(7, 7))
            if local_img:
                ax.imshow(local_img, extent=extent, alpha=1.0)

            lon_c, lat_c = cand['coordinates']
            candidate_line, = ax.plot(
                [lon_b, lon_c],
                [lat_b, lat_c],
                color=unified_color,
                linewidth=7.0,
                alpha=0.8,
                solid_capstyle='round',
                zorder=5,
            )
            ax.plot(
                lon_c,
                lat_c,
                'o',
                color=unified_color,
                markersize=5.5,
                markeredgecolor='white',
                markeredgewidth=1.1,
                alpha=0.85,
                zorder=6,
            )
            ax.plot(
                lon_b,
                lat_b,
                'o',
                color='yellow',
                markersize=7,
                markeredgecolor='black',
                markeredgewidth=0.8,
                zorder=7,
            )
            ax.text(
                0.02,
                0.98,
                f"OPTION {label_char}",
                transform=ax.transAxes,
                fontsize=14,
                color='white',
                backgroundcolor='black',
                verticalalignment='top',
                fontweight='bold',
            )
            ax.set_xlim(extent[0], extent[1])
            ax.set_ylim(extent[2], extent[3])
            ax.axis('off')

            buf = io.BytesIO()
            plt.savefig(buf, format='png', dpi=220, bbox_inches="tight", pad_inches=0)
            plt.close(fig)
            buf.seek(0)
            sub_images.append(Image.open(buf).convert("RGB"))

        count = len(sub_images)
        if count == 0:
            return None

        w, h = sub_images[0].size
        cols = 1 if count <= 2 else 2
        rows = math.ceil(count / cols)
        margin = 30
        grid_w = cols * w + (cols + 1) * margin
        grid_h = rows * h + (rows + 1) * margin
        grid = Image.new('RGB', (grid_w, grid_h), color='white')
        draw = ImageDraw.Draw(grid)

        for idx, img in enumerate(sub_images):
            r = idx // cols
            c = idx % cols
            x_offset = margin + c * (w + margin)
            y_offset = margin + r * (h + margin)
            grid.paste(img, (x_offset, y_offset))
            draw.rectangle([x_offset - 2, y_offset - 2, x_offset + w + 1, y_offset + h + 1], outline="black", width=4)
        return grid

    def _render_isolated_option_decision_images(self, local_img, local_traj_img, extent, road_graph, base_node, candidates):
        """
        One decision image per option. Each image contains only one orange
        candidate, while preserving the normal decision overlays for that option.
        This is used by the experimental isolated_batch vision mode.
        """
        option_images = []
        unified_color = '#FF4500'

        for i, cand in enumerate(candidates):
            if local_traj_img:
                fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 7), gridspec_kw={'wspace': 0.02})
            else:
                fig, ax1 = plt.subplots(1, 1, figsize=(7, 7))
                ax2 = None

            label_char = chr(65 + i)
            cand['visual_label'] = f"Option {label_char}"

            if local_img:
                ax1.imshow(local_img, extent=extent, alpha=1.0)
            self._draw_vectors_on_ax(ax1, extent, road_graph, base_node, cand, unified_color)
            ax1.text(0.02, 0.98, "Satellite", transform=ax1.transAxes,
                     fontsize=14, color='white', backgroundcolor='black',
                     verticalalignment='top', fontweight='bold')
            ax1.set_xlim(extent[0], extent[1])
            ax1.set_ylim(extent[2], extent[3])
            ax1.axis('off')

            if ax2 is not None:
                ax2.imshow(local_traj_img, extent=extent, alpha=1.0)
                self._draw_vectors_on_ax(ax2, extent, road_graph, base_node, cand, unified_color)
                ax2.text(0.02, 0.98, "GPS Traces", transform=ax2.transAxes,
                         fontsize=14, color='white', backgroundcolor='blue',
                         verticalalignment='top', fontweight='bold')
                ax2.set_xlim(extent[0], extent[1])
                ax2.set_ylim(extent[2], extent[3])
                ax2.axis('off')

            buf = io.BytesIO()
            plt.savefig(buf, format='png', dpi=240, bbox_inches="tight", pad_inches=0)
            plt.close(fig)
            buf.seek(0)
            raw_sub_img = Image.open(buf).convert("RGB")

            w, h = raw_sub_img.size
            header_h = 60
            card = Image.new('RGB', (w, h + header_h), color='black')
            card.paste(raw_sub_img, (0, header_h))
            draw = ImageDraw.Draw(card)
            try:
                font = ImageFont.truetype("arialbd.ttf", 45)
            except Exception:
                font = ImageFont.load_default()
            draw.text((20, 5), f"OPTION {label_char}", fill="white", font=font)
            option_images.append((label_char, card))

        return option_images

    def _render_surface_check_isolated_option_images(self, local_img, extent, base_node, candidates):
        """
        One satellite-only surface-check image per option. No road-network
        overlays, no lime incoming road, and no other orange candidates.
        """
        option_images = []
        lon_b, lat_b = base_node
        unified_color = '#FF4500'

        for i, cand in enumerate(candidates):
            label_char = chr(65 + i)
            fig, ax = plt.subplots(figsize=(7, 7))
            if local_img:
                ax.imshow(local_img, extent=extent, alpha=1.0)

            lon_c, lat_c = cand['coordinates']
            ax.plot(
                [lon_b, lon_c],
                [lat_b, lat_c],
                color=unified_color,
                linewidth=7.0,
                alpha=0.8,
                solid_capstyle='round',
                zorder=5,
            )
            ax.plot(
                lon_c,
                lat_c,
                'o',
                color=unified_color,
                markersize=5.5,
                markeredgecolor='white',
                markeredgewidth=1.1,
                alpha=0.85,
                zorder=6,
            )
            ax.plot(
                lon_b,
                lat_b,
                'o',
                color='yellow',
                markersize=7,
                markeredgecolor='black',
                markeredgewidth=0.8,
                zorder=7,
            )
            ax.text(
                0.02,
                0.98,
                f"OPTION {label_char}",
                transform=ax.transAxes,
                fontsize=14,
                color='white',
                backgroundcolor='black',
                verticalalignment='top',
                fontweight='bold',
            )
            ax.set_xlim(extent[0], extent[1])
            ax.set_ylim(extent[2], extent[3])
            ax.axis('off')

            buf = io.BytesIO()
            plt.savefig(buf, format='png', dpi=220, bbox_inches="tight", pad_inches=0)
            plt.close(fig)
            buf.seek(0)
            img = Image.open(buf).convert("RGB")
            option_images.append((label_char, img))

        return option_images

    def _draw_vectors_on_ax(self, ax, extent, road_graph, base_node, cand, unified_color):
        """Draw the road network, incoming path, candidate link and seed marker."""
        lon_b, lat_b = base_node
        lon_c, lat_c = cand['coordinates']

        try:
            query_mbr = MBR(extent[2], extent[0], extent[3], extent[1])
            nearby_edge_keys = road_graph.range_query(query_mbr)
            for u, v in nearby_edge_keys:
                data = road_graph[u][v]
                if 'geometry' in data:
                    try:
                        xs, ys = data['geometry'].xy
                        # A white outline keeps dark roads visible over the trajectory layer.
                        ax.plot(xs, ys, color='black', linewidth=3, zorder=3)
                    except:
                        pass
                else:
                    ax.plot([u[0], v[0]], [u[1], v[1]], color='black', linewidth=3, zorder=3)
        except:
            pass

        # Trace the incoming road beyond short segments to stabilize its direction.
        try:
            LOOKAHEAD_DIST = 25.0

            curr_node = base_node
            path_nodes = [curr_node]
            accumulated_dist = 0.0

            if road_graph.degree(base_node) == 1:
                prev_node = None

                while True:
                    neighbors = list(road_graph.neighbors(curr_node))

                    next_node = None
                    for n in neighbors:
                        if n != prev_node:
                            next_node = n
                            break

                    if not next_node:
                        break

                    edge_data = road_graph.get_edge_data(curr_node, next_node)
                    if isinstance(edge_data, dict) and 0 in edge_data:
                        edge_data = edge_data[0]

                    seg_len = edge_data.get('length', 0)

                    path_nodes.append(next_node)
                    accumulated_dist += seg_len

                    if accumulated_dist >= LOOKAHEAD_DIST:
                        break

                    # Stop at junctions where the predecessor is ambiguous.
                    if road_graph.degree(next_node) >= 3:
                        break

                    prev_node = curr_node
                    curr_node = next_node
            else:
                neighbors = list(road_graph.neighbors(base_node))
                if neighbors:
                    candidate_bearing = self._bearing_deg(base_node, cand['coordinates'])
                    best_neighbor = min(
                        neighbors,
                        key=lambda nb: self._circular_angle_diff_deg(
                            candidate_bearing,
                            self._bearing_deg(base_node, nb)
                        )
                    )
                    path_nodes = [base_node, best_neighbor]

            if len(path_nodes) > 1:
                for i in range(len(path_nodes) - 1):
                    n1 = path_nodes[i]
                    n2 = path_nodes[i + 1]

                    ax.plot([n1[0], n2[0]], [n1[1], n2[1]], color='white', linewidth=6, zorder=4)
                    ax.plot([n1[0], n2[0]], [n1[1], n2[1]], color='lime', linewidth=3, zorder=5)

        except Exception as e:
            print(f"Highlight macro incoming path failed: {e}")

        ax.plot([lon_b, lon_c], [lat_b, lat_c], color=unified_color, linewidth=4, zorder=5)
        ax.plot(lon_c, lat_c, 'o', color=unified_color, markersize=6, markeredgecolor='white', zorder=5)

        ax.plot(lon_b, lat_b, 'o', color='yellow', markersize=10, markeredgecolor='black', zorder=10)

    def generate_satellite_overlay(self, out_path, road_graph, base_node, candidates, radius, mode, filename_tag=None):
        """Crop aligned imagery and save the candidate montage or combined overlay."""
        bbox = self.calculate_bbox_from_center(base_node, radius)
        target_min_lon, target_min_lat, target_max_lon, target_max_lat = bbox

        config = read_config()
        decision_mode = str(
            os.getenv("TOPOMAP_VISION_DECISION_MODE")
            or config.get("VISION_DECISION_MODE", "montage")
        ).strip().lower().replace("-", "_")
        surface_precheck_raw = (
            os.getenv("TOPOMAP_ENABLE_SURFACE_PRECHECK")
            if os.getenv("TOPOMAP_ENABLE_SURFACE_PRECHECK") is not None
            else config.get("ENABLE_SURFACE_PRECHECK", True)
        )
        enable_surface_precheck = (
            str(surface_precheck_raw).strip().lower()
            not in {"0", "false", "no", "off", "disable", "disabled"}
        )
        use_traj = is_traj_visual_enabled(config)
        full_img_path = config['RS_IMG']['full_img_path']
        traj_img_path = config['RS_IMG'].get('full_traj_img_path')
        global_bound = config['RS_IMG']['global_bound']

        full_img = Image.open(full_img_path)
        traj_img_full = Image.open(traj_img_path).convert("RGBA") if use_traj and traj_img_path else None
        W, H = full_img.size
        g_min_lon, g_max_lon, g_min_lat, g_max_lat = tuple(map(float, global_bound.split(',')))

        px_min = int((target_min_lon - g_min_lon) / (g_max_lon - g_min_lon) * W)
        px_max = int((target_max_lon - g_min_lon) / (g_max_lon - g_min_lon) * W)
        # Latitude decreases down the image.
        py_min = int((g_max_lat - target_max_lat) / (g_max_lat - g_min_lat) * H)
        py_max = int((g_max_lat - target_min_lat) / (g_max_lat - g_min_lat) * H)

        px_min, px_max = max(0, px_min), min(W, px_max)
        py_min, py_max = max(0, py_min), min(H, py_max)

        # Recover bounds from pixel limits to align the vector overlay.
        act_min_lon = g_min_lon + (px_min / W) * (g_max_lon - g_min_lon)
        act_max_lon = g_min_lon + (px_max / W) * (g_max_lon - g_min_lon)
        act_max_lat = g_max_lat - (py_min / H) * (g_max_lat - g_min_lat)  # Invert the image y axis.
        act_min_lat = g_max_lat - (py_max / H) * (g_max_lat - g_min_lat)

        OFFSET_LON = float(config['RS_IMG'].get('offset_lon', -0.00006))  # negative shifts image west; positive shifts east
        OFFSET_LAT = float(config['RS_IMG'].get('offset_lat', 0.00008))  # negative shifts image south; positive shifts north

        def _clamp_offset(offset, min_v, max_v, values, margin_ratio=0.03):
            span = max(max_v - min_v, 1e-12)
            margin = span * margin_ratio
            low = max(v - max_v + margin for v in values)
            high = min(v - min_v - margin for v in values)
            if low > high:
                return offset
            return min(max(offset, low), high)

        overlay_lons = [float(base_node[0])]
        overlay_lats = [float(base_node[1])]
        for cand in candidates or []:
            try:
                coord = cand.get("coordinates", cand)
                overlay_lons.append(float(coord[0]))
                overlay_lats.append(float(coord[1]))
            except Exception:
                continue

        safe_offset_lon = _clamp_offset(OFFSET_LON, act_min_lon, act_max_lon, overlay_lons)
        safe_offset_lat = _clamp_offset(OFFSET_LAT, act_min_lat, act_max_lat, overlay_lats)
        if safe_offset_lon != OFFSET_LON or safe_offset_lat != OFFSET_LAT:
            _log.debug(
                f"[Overlay] Adjusted image offset near crop boundary: "
                f"lon {OFFSET_LON:.8f}->{safe_offset_lon:.8f}, "
                f"lat {OFFSET_LAT:.8f}->{safe_offset_lat:.8f}"
            )

        act_min_lon += safe_offset_lon
        act_max_lon += safe_offset_lon
        act_min_lat += safe_offset_lat
        act_max_lat += safe_offset_lat

        extent = [act_min_lon, act_max_lon, act_min_lat, act_max_lat]
        local_img = full_img.crop((px_min, py_min, px_max, py_max))
        local_traj_raw = (
            traj_img_full.crop((px_min, py_min, px_max, py_max))
            if traj_img_full is not None
            else Image.new("RGBA", local_img.size, (255, 255, 255, 255))
        )
        # Render the trajectory mask on a white background.
        data = np.array(local_traj_raw)
        gray = np.dot(data[..., :3], [0.2989, 0.5870, 0.1140])
        out_data = np.full(data.shape, 255, dtype=np.uint8)
        trace_mask = gray >= 20
        out_data[trace_mask, 0] = 60
        out_data[trace_mask, 1] = 100
        out_data[trace_mask, 2] = 255
        local_traj_img = None if traj_img_full is None else Image.fromarray(out_data)

        if mode == "montage":
            final_img = self._render_montage_mode(local_img, local_traj_img, extent, road_graph, base_node, candidates)
            surface_check_img = (
                self._render_surface_check_montage_mode(local_img, extent, base_node, candidates)
                if enable_surface_precheck
                else None
            )
            isolated_decision_images = []
            isolated_surface_images = []
            if decision_mode == "isolated_batch" and not use_traj:
                isolated_decision_images = self._render_isolated_option_decision_images(
                    local_img, local_traj_img, extent, road_graph, base_node, candidates
                )
                if enable_surface_precheck:
                    isolated_surface_images = self._render_surface_check_isolated_option_images(
                        local_img, extent, base_node, candidates
                    )
            filename_suffix = "_grid.png"
        else:
            final_img = self._render_overlaid_mode(local_img, local_traj_img, extent, road_graph, base_node, candidates)
            surface_check_img = None
            isolated_decision_images = []
            isolated_surface_images = []
            filename_suffix = "_overlay.png"

        # Montage mode with empty candidates returns None; skip image generation in this case.
        if final_img is None:
            return {
                "preview_image_url": None,
                "clean_rsimage_url": None
            }

        tag = f"_{str(filename_tag)}" if filename_tag else ""
        img_filename = f"vis_{base_node[0]}_{base_node[1]}{tag}{filename_suffix}"
        full_path = os.path.join(out_path, img_filename)
        final_img.save(full_path)
        surface_check_path = None
        if surface_check_img is not None:
            surface_check_path = os.path.join(out_path, f"surface_check_{base_node[0]}_{base_node[1]}{tag}.png")
            # Give the surface-check VLM a little more pixel budget for short
            # candidate segments without changing the final decision montage.
            surface_scale = 1.5
            surface_check_img = surface_check_img.resize(
                (
                    max(1, int(surface_check_img.width * surface_scale)),
                    max(1, int(surface_check_img.height * surface_scale)),
                ),
                Image.Resampling.LANCZOS,
            )
            surface_check_img.save(surface_check_path)
        isolated_decision_option_paths = []
        isolated_surface_option_paths = []
        for label_char, img in isolated_decision_images:
            option_path = os.path.join(
                out_path,
                f"isolated_decision_{base_node[0]}_{base_node[1]}{tag}_{label_char}.png",
            )
            img.save(option_path)
            isolated_decision_option_paths.append(option_path)
        for label_char, img in isolated_surface_images:
            option_path = os.path.join(
                out_path,
                f"isolated_surface_{base_node[0]}_{base_node[1]}{tag}_{label_char}.png",
            )
            surface_scale = 1.5
            img = img.resize(
                (
                    max(1, int(img.width * surface_scale)),
                    max(1, int(img.height * surface_scale)),
                ),
                Image.Resampling.LANCZOS,
            )
            img.save(option_path)
            isolated_surface_option_paths.append(option_path)
        rs_path = os.path.join(out_path, f"rs_{base_node[0]}_{base_node[1]}{tag}.png")
        local_img.save(rs_path)
        # Keep local paths if URL creation fails.
        try:
            res_img = self.get_connect_option(full_path)
            preview_image_url = res_img["image_url"]
        except Exception as e:
            print(f"      [Overlay URL Fallback] preview upload failed: {e}")
            preview_image_url = None

        surface_check_image_url = None
        if surface_check_path is not None:
            try:
                res_surface = self.get_connect_option(surface_check_path)
                surface_check_image_url = res_surface["image_url"]
            except Exception as e:
                print(f"      [Overlay URL Fallback] surface-check upload failed: {e}")
                surface_check_image_url = None

        isolated_decision_option_urls = []
        for option_path in isolated_decision_option_paths:
            try:
                res_option = self.get_connect_option(option_path)
                isolated_decision_option_urls.append(res_option["image_url"])
            except Exception as e:
                print(f"      [Overlay URL Fallback] isolated decision upload failed: {e}")
                isolated_decision_option_urls.append(None)

        isolated_surface_option_urls = []
        for option_path in isolated_surface_option_paths:
            try:
                res_option = self.get_connect_option(option_path)
                isolated_surface_option_urls.append(res_option["image_url"])
            except Exception as e:
                print(f"      [Overlay URL Fallback] isolated surface upload failed: {e}")
                isolated_surface_option_urls.append(None)

        try:
            res_rs = self.get_connect_option(rs_path)
            clean_rsimage_url = res_rs["image_url"]
        except Exception as e:
            print(f"      [Overlay URL Fallback] rs upload failed: {e}")
            clean_rsimage_url = None

        return {
            "preview_image_url": preview_image_url,
            "clean_rsimage_url": clean_rsimage_url,
            "preview_image_path": full_path,
            "has_trajectory_panel": local_traj_img is not None and mode == "montage",
            "clean_rsimage_path": rs_path,
            "surface_check_image_url": surface_check_image_url,
            "surface_check_image_path": surface_check_path,
            "isolated_decision_option_urls": isolated_decision_option_urls,
            "isolated_decision_option_paths": isolated_decision_option_paths,
            "isolated_surface_option_urls": isolated_surface_option_urls,
            "isolated_surface_option_paths": isolated_surface_option_paths,
        }

    def visualize_flow_results_internally(self, road_graph, base_node, flows, radius, out_path, virtual_candidates=None):
        """Render local trajectory clusters and their dominant directions for inspection."""

        fig, ax = plt.subplots(figsize=(14, 14))
        bbox = self.calculate_bbox_from_center(base_node, radius)
        query_mbr = MBR(bbox[1], bbox[0], bbox[3], bbox[2])

        nearby_road_eids = road_graph.range_query(query_mbr)
        for u, v in nearby_road_eids:
            data = road_graph[u][v]
            if 'geometry' in data:
                try:
                    xs, ys = data['geometry'].xy
                    road_line, = ax.plot(xs, ys, color='black', linewidth=1.6, zorder=8)
                    road_line.set_path_effects([
                        PathEffects.Stroke(linewidth=2.6, foreground='white', alpha=0.85),
                        PathEffects.Normal()
                    ])
                except:
                    pass
            else:
                road_line, = ax.plot([u[0], v[0]], [u[1], v[1]], color='black', linewidth=1.6, zorder=8)
                road_line.set_path_effects([
                    PathEffects.Stroke(linewidth=2.6, foreground='white', alpha=0.85),
                    PathEffects.Normal()
                ])

        cluster_colors = [
            '#1f77b4',
            '#ff7f0e',
            '#2ca02c',
            '#d62728',
            '#9467bd',
            '#8c564b',
            '#e377c2',
            '#7f7f7f',
            '#bcbd22',
            '#17becf'
        ]

        if flows != "No data":
            for i, flow in enumerate(flows):
                color = cluster_colors[i % len(cluster_colors)]
                member_segments = flow.get('member_segments')
                member_ids = list(dict.fromkeys(flow.get('member_traj_ids', [])))
                all_flow_segments = []
                points_in_box_x = []
                points_in_box_y = []

                for tid in member_ids:
                    if tid < 0 or tid >= len(self.trajectories):
                        continue
                    traj = self.trajectories[tid]
                    coords = traj.coords
                    n = len(coords)
                    current_segment = set()

                    for k in range(n):
                        x, y = coords[k]
                        if bbox[0] <= x <= bbox[2] and bbox[1] <= y <= bbox[3]:
                            points_in_box_x.append(x)
                            points_in_box_y.append(y)
                            # Include adjacent samples when a track crosses the crop boundary.
                            if (k > 0 and (k - 1, k) not in current_segment and
                                    bbox[0] <= coords[k - 1][0] <= bbox[2] and
                                    bbox[1] <= coords[k - 1][1] <= bbox[3]):
                                all_flow_segments.append([coords[k - 1], coords[k]])
                                current_segment.add((k - 1, k))

                            if (k < n - 1 and (k, k + 1) not in current_segment and
                                    bbox[0] <= coords[k + 1][0] <= bbox[2] and
                                    bbox[1] <= coords[k + 1][1] <= bbox[3]):
                                all_flow_segments.append([coords[k], coords[k + 1]])
                                current_segment.add((k, k + 1))
                if member_segments and not all_flow_segments:
                    seen_seg = set()
                    for seg in member_segments:
                        try:
                            (x1, y1), (x2, y2) = seg
                        except Exception:
                            continue
                        key = tuple(round(v, 9) for v in (x1, y1, x2, y2))
                        if key in seen_seg:
                            continue
                        seen_seg.add(key)

                        p1_in = (bbox[0] <= x1 <= bbox[2] and bbox[1] <= y1 <= bbox[3])
                        p2_in = (bbox[0] <= x2 <= bbox[2] and bbox[1] <= y2 <= bbox[3])
                        if p1_in:
                            points_in_box_x.append(x1)
                            points_in_box_y.append(y1)
                        if p2_in:
                            points_in_box_x.append(x2)
                            points_in_box_y.append(y2)
                        if p1_in and p2_in:
                            all_flow_segments.append([(x1, y1), (x2, y2)])

                if all_flow_segments:
                    filtered_lines = [line for line in all_flow_segments if
                                      np.sqrt((line[0][0] - line[1][0]) ** 2 + (line[0][1] - line[1][1]) ** 2) < 0.0008]

                    lc = LineCollection(filtered_lines, colors=color, linewidths=1.0, alpha=0.42, zorder=4)
                    ax.add_collection(lc)
                if points_in_box_x:
                    ax.scatter(points_in_box_x, points_in_box_y, color=color, s=4, alpha=0.48, zorder=5)

                angle_rad = np.radians(flow['dominant_angle'])

                lat_rad = np.radians(base_node[1])
                cos_lat = np.cos(lat_rad)

                dx = np.cos(angle_rad) * 0.0001 / cos_lat
                dy = np.sin(angle_rad) * 0.0001

                ax.annotate(
                    '',
                    xy=(base_node[0] + dx, base_node[1] + dy),
                    xytext=(base_node[0], base_node[1]),
                    arrowprops=dict(
                        arrowstyle='->',
                        color='red',
                        lw=2
                    ),
                    zorder=10
                )

        if virtual_candidates:
            for cand in virtual_candidates:
                pt = cand.get("coordinates", cand)
                if not pt or len(pt) < 2:
                    continue
                vx, vy = float(pt[0]), float(pt[1])
                vline, = ax.plot(
                    [base_node[0], vx],
                    [base_node[1], vy],
                    color='#ff00ff',
                    linewidth=2.2,
                    alpha=0.95,
                    zorder=15
                )
                vline.set_path_effects([
                    PathEffects.Stroke(linewidth=3.2, foreground='white', alpha=0.9),
                    PathEffects.Normal()
                ])
                ax.plot(vx, vy, 'o', color='#ff00ff', markersize=6, markeredgecolor='white', zorder=16)

        ax.plot(base_node[0], base_node[1], 'o', color='yellow', markersize=12, markeredgecolor='black', zorder=20)

        ax.set_aspect('equal')
        ax.set_xlim(bbox[0], bbox[2])
        ax.set_ylim(bbox[1], bbox[3])
        # Force full lon/lat tick labels (disable Matplotlib offset like +1.0895e2)
        ax.ticklabel_format(style='plain', useOffset=False, axis='both')
        xfmt = ScalarFormatter(useOffset=False)
        yfmt = ScalarFormatter(useOffset=False)
        xfmt.set_scientific(False)
        yfmt.set_scientific(False)
        ax.xaxis.set_major_formatter(xfmt)
        ax.yaxis.set_major_formatter(yfmt)
        img_filename = f"traj_flow_{base_node[0]}_{base_node[1]}.png"
        full_path = os.path.join(out_path, img_filename)
        plt.savefig(full_path, dpi=800, bbox_inches='tight')
        plt.close()
        res_img = self.get_connect_option(full_path)
        return {
            "image_url": res_img.get("image_url"),
            "local_path": full_path
        }

    def get_dominant_flow_features(
            self,
            base_node,
            forward_dist=0.0001,
            search_span_deg=0.0002,
            distance_gate_deg=0.0001,
            max_analysis_samples=2000,
            coarse_candidate_cap=None,
            return_debug=False
    ):
        """Estimate dominant local traffic directions near the seed."""
        base_pt = Point(base_node)
        search_bbox = (
            base_node[0] - search_span_deg,
            base_node[1] - search_span_deg,
            base_node[0] + search_span_deg,
            base_node[1] + search_span_deg
        )
        candidate_ids = list(self.traj_index.intersection(search_bbox))
        # Node-specific deterministic sampler to keep debug visualizations reproducible.
        seed = (
            int(round(abs(base_node[0]) * 1e7)) * 73856093
            ^ int(round(abs(base_node[1]) * 1e7)) * 19349663
        ) & 0xFFFFFFFF
        local_rng = random.Random(seed)
        if coarse_candidate_cap is not None and coarse_candidate_cap > 0 and len(candidate_ids) > coarse_candidate_cap:
            candidate_ids = local_rng.sample(sorted(candidate_ids), coarse_candidate_cap)
        valid_candidate_ids = []

        for c_id in candidate_ids:
            traj = self.trajectories[c_id]
            if traj.distance(base_pt) <= distance_gate_deg:
                valid_candidate_ids.append(c_id)

        # Cap samples in dense areas.
        if max_analysis_samples is not None and max_analysis_samples > 0 and len(valid_candidate_ids) > max_analysis_samples:
            valid_candidate_ids = local_rng.sample(sorted(valid_candidate_ids), max_analysis_samples)

        flow_vectors = []

        for c_id in valid_candidate_ids:
            traj = self.trajectories[c_id]

            proj_dist = traj.project(base_pt)
            lat_rad = math.radians(base_node[1])
            cos_lat = math.cos(lat_rad)

            if proj_dist < forward_dist or proj_dist + forward_dist > traj.length:
                # Only one side of the observation window is available.
                p_curr = traj.interpolate(proj_dist)
                p_fwd = traj.interpolate(min(proj_dist + forward_dist, traj.length))
                v_fwd = np.array([(p_fwd.x - p_curr.x) * cos_lat, p_fwd.y - p_curr.y])
                norm = np.linalg.norm(v_fwd)
                if norm > 1e-8:
                    mx = (p_curr.x + p_fwd.x) * 0.5
                    my = (p_curr.y + p_fwd.y) * 0.5
                    flow_vectors.append({
                        'id': c_id,
                        'vec': v_fwd / norm,
                        'angle': (math.degrees(math.atan2(v_fwd[1], v_fwd[0])) + 360) % 360,
                        'segment': ((p_curr.x, p_curr.y), (p_fwd.x, p_fwd.y)),
                        'mid_dist2': (mx - base_node[0]) ** 2 + (my - base_node[1]) ** 2
                    })
                continue

            p_back = traj.interpolate(proj_dist - forward_dist)
            p_curr = traj.interpolate(proj_dist)
            p_fwd = traj.interpolate(proj_dist + forward_dist)

            v_back = np.array([(p_curr.x - p_back.x) * cos_lat, p_curr.y - p_back.y])
            v_fwd = np.array([(p_fwd.x - p_curr.x) * cos_lat, p_fwd.y - p_curr.y])

            n_back, n_fwd = np.linalg.norm(v_back), np.linalg.norm(v_fwd)
            if n_back < 1e-8 or n_fwd < 1e-8: continue

            v_back_unit, v_fwd_unit = v_back / n_back, v_fwd / n_fwd
            cos_sim = np.dot(v_back_unit, v_fwd_unit)

            if cos_sim > 0.9:
                # Merge nearly straight directions to reduce noise.
                v_avg = (v_back_unit + v_fwd_unit) / 2
                norm_avg = np.linalg.norm(v_avg)
                if norm_avg > 1e-8:
                    ang = (math.degrees(math.atan2(v_avg[1], v_avg[0])) + 360) % 360
                    mx = (p_back.x + p_fwd.x) * 0.5
                    my = (p_back.y + p_fwd.y) * 0.5
                    flow_vectors.append({
                        'id': c_id,
                        'vec': v_avg / norm_avg,
                        'angle': ang,
                        'segment': ((p_back.x, p_back.y), (p_fwd.x, p_fwd.y)),
                        'mid_dist2': (mx - base_node[0]) ** 2 + (my - base_node[1]) ** 2
                    })
            else:
                # A turn contributes both incoming and outgoing directions.
                ang_back = (math.degrees(math.atan2(v_back_unit[1], v_back_unit[0])) + 360) % 360
                mx_back = (p_back.x + p_curr.x) * 0.5
                my_back = (p_back.y + p_curr.y) * 0.5
                flow_vectors.append({
                    'id': c_id,
                    'vec': v_back_unit,
                    'angle': ang_back,
                    'segment': ((p_back.x, p_back.y), (p_curr.x, p_curr.y)),
                    'mid_dist2': (mx_back - base_node[0]) ** 2 + (my_back - base_node[1]) ** 2
                })

                ang_fwd = (math.degrees(math.atan2(v_fwd_unit[1], v_fwd_unit[0])) + 360) % 360
                mx_fwd = (p_curr.x + p_fwd.x) * 0.5
                my_fwd = (p_curr.y + p_fwd.y) * 0.5
                flow_vectors.append({
                    'id': c_id,
                    'vec': v_fwd_unit,
                    'angle': ang_fwd,
                    'segment': ((p_curr.x, p_curr.y), (p_fwd.x, p_fwd.y)),
                    'mid_dist2': (mx_fwd - base_node[0]) ** 2 + (my_fwd - base_node[1]) ** 2
                })

        if not flow_vectors:
            if return_debug:
                flow_meta = self._build_flow_meta(
                    candidate_count=len(candidate_ids),
                    valid_candidate_count=len(valid_candidate_ids),
                    flow_vector_count=0,
                    dominant_flows=[]
                )
                return {
                    "dominant_flows": [],
                    "flow_vectors": [],
                    "candidate_ids": candidate_ids,
                    "valid_candidate_ids": valid_candidate_ids,
                    "flow_meta": flow_meta
                }
            return "No data"

        cluster_method = str(load_from_config("FLOW_CLUSTER_METHOD", "dbscan")).strip().lower()
        dominant_flows = self._internal_cluster_flows(flow_vectors, method=cluster_method)
        flow_meta = self._build_flow_meta(
            candidate_count=len(candidate_ids),
            valid_candidate_count=len(valid_candidate_ids),
            flow_vector_count=len(flow_vectors),
            dominant_flows=dominant_flows
        )
        if return_debug:
            return {
                "dominant_flows": dominant_flows,
                "flow_vectors": flow_vectors,
                "candidate_ids": candidate_ids,
                "valid_candidate_ids": valid_candidate_ids,
                "flow_meta": flow_meta
            }
        return dominant_flows

    def _build_flow_meta(self, candidate_count, valid_candidate_count, flow_vector_count, dominant_flows):
        """
        Build a compact reliability summary so downstream steps can keep behavior
        consistent with trajectory data quality.
        """
        unique_traj_ids = set()
        top_conf = 0.0
        top_flow_count = 0
        if isinstance(dominant_flows, list):
            for idx, flow in enumerate(dominant_flows):
                conf = float(flow.get("confidence", 0.0) or 0.0)
                if idx == 0:
                    top_conf = conf
                    top_flow_count = int(flow.get("flow_count", 0) or 0)
                for tid in (flow.get("member_traj_ids") or []):
                    try:
                        unique_traj_ids.add(int(tid))
                    except (TypeError, ValueError):
                        continue

        if not unique_traj_ids and flow_vector_count > 0 and isinstance(dominant_flows, list):
            # Fallback: still expose the vector count signal even if member ids are absent.
            unique_traj_count = int(valid_candidate_count)
        else:
            unique_traj_count = int(len(unique_traj_ids))

        has_minimum_independent_support = (
            unique_traj_count >= 12
            and top_flow_count >= 12
            and top_conf >= 0.25
        )
        dense_strong = (
            unique_traj_count >= 45
            and top_flow_count >= 30
            and top_conf >= 0.30
        )
        directional_strong = (
            unique_traj_count >= 25
            and top_flow_count >= 20
            and top_conf >= 0.60
        )
        if flow_vector_count <= 0 or valid_candidate_count <= 0:
            reliability = "NONE"
            quality_note = "No usable trajectory vectors near this base node."
        elif flow_vector_count < 15 or unique_traj_count < 10:
            reliability = "NONE"
            quality_note = (
                f"Trajectory evidence is very sparse "
                f"(vectors={flow_vector_count}, unique_traj={unique_traj_count})."
            )
        elif not has_minimum_independent_support:
            reliability = "WEAK"
            quality_note = (
                f"Trajectory evidence does not meet the minimum independent support floor "
                f"(vectors={flow_vector_count}, unique_traj={unique_traj_count}, "
                f"top_flow_count={top_flow_count}, top_conf={top_conf:.2f})."
            )
        elif dense_strong or directional_strong:
            reliability = "STRONG"
            if directional_strong and not dense_strong:
                quality_note = (
                    f"Trajectory evidence is directionally strong "
                    f"(vectors={flow_vector_count}, unique_traj={unique_traj_count}, "
                    f"top_conf={top_conf:.2f}, top_flow_count={top_flow_count})."
                )
            else:
                quality_note = (
                    f"Trajectory evidence is strong "
                    f"(vectors={flow_vector_count}, unique_traj={unique_traj_count}, top_conf={top_conf:.2f})."
                )
        else:
            reliability = "WEAK"
            quality_note = (
                f"Trajectory evidence passes the minimum floor but is not strong enough "
                f"for virtual synthesis "
                f"(vectors={flow_vector_count}, unique_traj={unique_traj_count}, "
                f"top_flow_count={top_flow_count}, top_conf={top_conf:.2f})."
            )

        allow_flow_virtual = (
            reliability == "STRONG"
            and top_conf >= 0.30
            and top_flow_count >= 20
        )
        max_multi_select = 2 if reliability == "STRONG" else 1

        return {
            "reliability": reliability,
            "quality_note": quality_note,
            "candidate_count": int(candidate_count),
            "valid_candidate_count": int(valid_candidate_count),
            "flow_vector_count": int(flow_vector_count),
            "unique_traj_count": int(unique_traj_count),
            "top_confidence": float(round(top_conf, 3)),
            "second_confidence": 0.0,
            "top_flow_count": int(top_flow_count),
            "allow_flow_virtual": bool(allow_flow_virtual),
            "max_multi_select": int(max_multi_select)
        }

    def _internal_cluster_flows(self, vector_list, eps=0.60, min_samples=2, method="dbscan"):
        method_norm = str(method).strip().lower()
        if method_norm in {"peak", "peaks", "peak_hist", "hist_peak"}:
            return self._internal_cluster_flows_peak(vector_list)

        X = []

        for v in vector_list:
            theta_rad = math.radians(v['angle'])
            X.append([
                math.cos(2 * theta_rad),
                math.sin(2 * theta_rad)
            ])

        X = np.array(X)

        db = DBSCAN(
            eps=eps,
            min_samples=min_samples,
            metric='euclidean'
        ).fit(X)

        labels = db.labels_

        results = []
        total_count = len(vector_list)

        for label in set(labels):
            if label == -1:
                continue

            cluster_idx = np.where(labels == label)[0]

            avg_x = np.mean(X[cluster_idx, 0])
            avg_y = np.mean(X[cluster_idx, 1])

            norm = math.sqrt(avg_x ** 2 + avg_y ** 2)
            if norm < 1e-8:
                continue

            avg_angle = (math.degrees(math.atan2(avg_y, avg_x)) / 2 + 180) % 180

            rep_x = math.cos(math.radians(avg_angle))
            rep_y = math.sin(math.radians(avg_angle))

            # Keep one representative segment per trajectory in each cluster.
            # If one trajectory contributes to two different clusters, it will still
            # have one segment in each cluster.
            best_by_tid = {}
            for i in cluster_idx:
                item = vector_list[i]
                tid = item.get('id')
                if tid is None:
                    continue
                prev = best_by_tid.get(tid)
                if prev is None or item.get('mid_dist2', float('inf')) < prev.get('mid_dist2', float('inf')):
                    best_by_tid[tid] = item

            member_ids = list(best_by_tid.keys())
            member_segments = [
                best_by_tid[tid].get('segment')
                for tid in member_ids
                if best_by_tid[tid].get('segment') is not None
            ]

            results.append({
                'dominant_angle': round(avg_angle, 1),
                'representative_vec': (rep_x, rep_y),
                'flow_count': len(cluster_idx),
                'confidence': round(len(cluster_idx) / total_count, 2),
                'member_traj_ids': member_ids,
                'member_segments': member_segments
            })

        return sorted(results, key=lambda x: x['flow_count'], reverse=True)

    @staticmethod
    def _axial_angle_diff_deg(a, b):
        """
        Axial angle difference in [0, 90].
        Both a and b are expected in [0, 180).
        """
        diff = abs(a - b)
        if diff > 90:
            diff = 180 - diff
        return diff

    def _lonlat_to_local_xy_m(self, pt, base_node, cos_lat=None):
        if cos_lat is None:
            cos_lat = max(abs(math.cos(math.radians(base_node[1]))), 1e-6)
        dx = (pt[0] - base_node[0]) * 111320.0 * cos_lat
        dy = (pt[1] - base_node[1]) * 111320.0
        return float(dx), float(dy)

    def _local_xy_m_to_lonlat(self, x_m, y_m, base_node, cos_lat=None):
        if cos_lat is None:
            cos_lat = max(abs(math.cos(math.radians(base_node[1]))), 1e-6)
        lon = base_node[0] + x_m / (111320.0 * cos_lat)
        lat = base_node[1] + y_m / 111320.0
        return float(lon), float(lat)

    def _estimate_continuous_support_endpoint_m(
            self,
            abs_s_values,
            bin_size_m=2.0,
            min_bin_support=5,
            max_gap_bins=2,
            min_run_bins=3,
            min_endpoint_m=5.0,
            max_endpoint_m=80.0,
            start_anchor_max_m=12.0,
            center_median_abs_gate_m=None,
            center_mean_abs_gate_m=None,
            max_center_offset_gap_bins=2,
    ):
        if not abs_s_values:
            return None

        samples = []
        for item in abs_s_values:
            if isinstance(item, (list, tuple)) and len(item) >= 2:
                s_val = float(item[0])
                d_val = float(item[1])
            else:
                s_val = float(item)
                d_val = None
            samples.append((s_val, d_val))

        max_s = float(max(s for s, _ in samples))
        if max_s < min_endpoint_m:
            return None

        n_bins = int(math.ceil(max_s / bin_size_m)) + 1
        counts = [0] * n_bins
        offsets_by_bin = [[] for _ in range(n_bins)]
        for s, d in samples:
            if s < 0:
                continue
            idx = min(int(s // bin_size_m), n_bins - 1)
            counts[idx] += 1
            if d is not None:
                offsets_by_bin[idx].append(float(d))

        def _bin_is_centered(bin_idx):
            offsets = offsets_by_bin[bin_idx]
            if not offsets:
                return True
            median_gate = center_median_abs_gate_m
            mean_gate = center_mean_abs_gate_m
            if median_gate is None and mean_gate is None:
                return True
            median_abs = float(np.median([abs(v) for v in offsets]))
            mean_signed = float(np.mean(offsets))
            if median_gate is not None and median_abs > float(median_gate):
                return False
            if mean_gate is not None and abs(mean_signed) > float(mean_gate):
                return False
            return True

        anchor_limit_bin = int(max(0, start_anchor_max_m // bin_size_m))
        start_bin = None
        for i in range(min(n_bins, anchor_limit_bin + 1)):
            if counts[i] >= min_bin_support and _bin_is_centered(i):
                start_bin = i
                break
        if start_bin is None:
            return None

        support_bins = 1
        farthest_bin = start_bin
        gap_count = 0
        center_gap_count = 0

        for i in range(start_bin + 1, n_bins):
            if counts[i] >= min_bin_support:
                if not _bin_is_centered(i):
                    center_gap_count += 1
                    if center_gap_count > int(max_center_offset_gap_bins):
                        break
                    continue
                support_bins += 1
                farthest_bin = i
                gap_count = 0
                center_gap_count = 0
            else:
                gap_count += 1
                if gap_count > max_gap_bins:
                    break

        if support_bins < min_run_bins:
            return None

        endpoint_m = (farthest_bin + 0.5) * bin_size_m
        if endpoint_m < min_endpoint_m:
            return None
        endpoint_m = min(endpoint_m, max_endpoint_m)

        return {
            "endpoint_m": float(endpoint_m),
            "support_bins": int(support_bins),
            "start_bin": int(start_bin),
            "end_bin": int(farthest_bin),
            "center_median_abs_gate_m": (
                float(center_median_abs_gate_m)
                if center_median_abs_gate_m is not None else None
            ),
            "center_mean_abs_gate_m": (
                float(center_mean_abs_gate_m)
                if center_mean_abs_gate_m is not None else None
            ),
            "max_center_offset_gap_bins": int(max_center_offset_gap_bins),
        }

    def _best_flow_mismatch_deg(self, base_node, candidates, flow_angle_deg):
        if not candidates:
            return 180.0
        cos_lat = max(abs(math.cos(math.radians(base_node[1]))), 1e-6)
        best = 180.0
        for cand in candidates:
            pt = cand.get("coordinates", cand)
            if not pt or len(pt) < 2:
                continue
            dx = (pt[0] - base_node[0]) * cos_lat
            dy = pt[1] - base_node[1]
            if abs(dx) < 1e-12 and abs(dy) < 1e-12:
                continue
            cand_angle = (math.degrees(math.atan2(dy, dx)) + 360.0) % 180.0
            diff = self._axial_angle_diff_deg(cand_angle, flow_angle_deg)
            if diff < best:
                best = diff
        return float(best)

    def _collect_flow_side_samples_from_member_trajs(
            self,
            base_node,
            member_traj_ids,
            ux,
            uy,
            nx,
            ny,
            corridor_half_width_m,
            max_endpoint_m=70.0,
            point_stride=1,
            max_points_per_traj=220,
            max_total_points=45000
    ):
        """
        Collect along-flow distance samples from full trajectory geometries.
        This keeps flow direction inferred from local vectors, while allowing
        endpoint density to reflect the true corridor extent.
        """
        side_samples = {1: [], -1: []}
        if not member_traj_ids or not hasattr(self, "trajectories"):
            return side_samples, 0, 0

        cos_lat = max(abs(math.cos(math.radians(base_node[1]))), 1e-6)
        used_traj_count = 0
        sampled_point_count = 0
        s_cap = max(20.0, float(max_endpoint_m) * 1.6)

        for tid_raw in member_traj_ids:
            if sampled_point_count >= max_total_points:
                break
            try:
                tid = int(tid_raw)
            except (TypeError, ValueError):
                continue
            if tid < 0 or tid >= len(self.trajectories):
                continue

            traj = self.trajectories[tid]
            coords = list(traj.coords)
            if len(coords) < 2:
                continue

            used_traj_count += 1
            stride = max(1, int(point_stride))
            if len(coords) > max_points_per_traj:
                stride = max(stride, int(math.ceil(len(coords) / float(max_points_per_traj))))

            for i in range(0, len(coords), stride):
                lon, lat = coords[i]
                x_m, y_m = self._lonlat_to_local_xy_m((lon, lat), base_node, cos_lat=cos_lat)
                s = x_m * ux + y_m * uy
                if abs(s) < 1e-6 or abs(s) > s_cap:
                    continue
                d = x_m * nx + y_m * ny
                if abs(d) > corridor_half_width_m:
                    continue
                side = 1 if s > 0 else -1
                side_samples[side].append((abs(s), d))
                sampled_point_count += 1
                if sampled_point_count >= max_total_points:
                    break

        return side_samples, used_traj_count, sampled_point_count

    def _analyze_candidate_support_profile(
            self,
            base_node,
            candidate_node,
            support_traj_ids,
            lateral_gate_m=8.0,
            point_stride=2,
            max_points_per_traj=220,
            max_total_points=50000,
            min_region_support=5,
            center_window_ratio=0.18,
            lateral_median_gate=30.0,
            lateral_bias_gate=15.0,
            directional_angle_gate_deg=35.0,
            bin_size_m=4.0,
            min_support_trajs_for_risk=6,
            borrowed_verified_ratio_gate=0.2,
            min_coverage_ratio_for_risk=0.25,
            short_connector_len_m=25.0,
            short_connector_extension_m=20.0
    ):
        """
        Analyze whether candidate support looks like true along-connection support
        or borrowed support from nearby but direction-mismatched trajectories.

        Core strategy:
        1) Build support on trajectory-segment level (not raw sampled points only).
        2) Use candidate-vs-segment direction angle gate as primary validity filter.
        3) Compute verified support ratios and only then evaluate profile/drift.
        """
        result = {
            "risk_level": "LOW",
            "risk_reason": "insufficient_data",
            "decision_stage": "none",
            "nearby_traj_count": 0,
            "matched_flow_traj_count": 0,
            "coverage_ratio_along_candidate": 0.0,
            "verified_support_ratio": 0.0,
            "lateral_median_abs_m": 0.0,
            "lateral_mean_signed_m": 0.0
        }
        if not support_traj_ids or not hasattr(self, "trajectories"):
            return result

        support_traj_id_set = set()
        for tid_raw in support_traj_ids:
            try:
                support_traj_id_set.add(int(tid_raw))
            except (TypeError, ValueError):
                continue
        if not support_traj_id_set:
            return result

        cos_lat = max(abs(math.cos(math.radians(base_node[1]))), 1e-6)
        dx = (candidate_node[0] - base_node[0]) * 111320.0 * cos_lat
        dy = (candidate_node[1] - base_node[1]) * 111320.0
        seg_len = math.sqrt(dx * dx + dy * dy)
        if seg_len < 2.0:
            result["risk_reason"] = "candidate_too_short"
            return result

        ux, uy = dx / seg_len, dy / seg_len
        nx, ny = -uy, ux
        angle_gate = float(max(0.0, min(89.9, directional_angle_gate_deg)))
        cos_gate = math.cos(math.radians(angle_gate))
        bin_size = max(1.0, float(bin_size_m))
        bin_count = max(1, int(math.ceil(seg_len / bin_size)))
        min_support_trajs = max(1, int(min_support_trajs_for_risk))
        coverage_gate = float(max(0.0, min(1.0, min_coverage_ratio_for_risk)))
        verified_gate = float(max(0.0, min(1.0, borrowed_verified_ratio_gate)))
        short_connector_mode = seg_len <= float(short_connector_len_m)
        projection_start = 0.0
        projection_end = seg_len
        if short_connector_mode:
            extension_m = max(0.0, float(short_connector_extension_m))
            projection_start = -extension_m
            projection_end = seg_len + extension_m
        coverage_bin_count = bin_count

        center_offsets = []
        total_points = 0
        nearby_traj_ids = set()
        matched_traj_ids = set()
        coverage_bins = set()

        margin_m = max(float(lateral_gate_m) + 8.0, 12.0)
        lon_margin = margin_m / (111320.0 * cos_lat)
        lat_margin = margin_m / 111320.0
        query_bbox = (
            min(base_node[0], candidate_node[0]) - lon_margin,
            min(base_node[1], candidate_node[1]) - lat_margin,
            max(base_node[0], candidate_node[0]) + lon_margin,
            max(base_node[1], candidate_node[1]) + lat_margin,
        )

        local_traj_ids = []
        seen_local_ids = set()
        try:
            for tid_raw in self.traj_index.intersection(query_bbox):
                try:
                    tid = int(tid_raw)
                except (TypeError, ValueError):
                    continue
                if tid in seen_local_ids:
                    continue
                seen_local_ids.add(tid)
                if tid not in support_traj_id_set:
                    continue
                local_traj_ids.append(tid)
        except Exception:
            local_traj_ids = []

        if len(local_traj_ids) > 2500:
            step = max(1, int(math.ceil(len(local_traj_ids) / 2500.0)))
            local_traj_ids = local_traj_ids[::step][:2500]

        for tid in local_traj_ids:
            if total_points >= max_total_points:
                break
            if tid < 0 or tid >= len(self.trajectories):
                continue
            traj = self.trajectories[tid]
            coords = list(traj.coords)
            if len(coords) < 2:
                continue

            stride = max(1, int(point_stride))
            if len(coords) > max_points_per_traj:
                stride = max(stride, int(math.ceil(len(coords) / float(max_points_per_traj))))

            local_pts = []
            for i in range(0, len(coords), stride):
                x_m, y_m = self._lonlat_to_local_xy_m(coords[i], base_node, cos_lat=cos_lat)
                local_pts.append((float(x_m), float(y_m)))
                if len(local_pts) >= max_points_per_traj:
                    break
            if len(local_pts) < 2:
                continue

            traj_is_nearby = False
            traj_is_matched = False

            for i in range(len(local_pts) - 1):
                x0, y0 = local_pts[i]
                x1, y1 = local_pts[i + 1]
                vx = x1 - x0
                vy = y1 - y0
                v_norm = math.sqrt(vx * vx + vy * vy)
                if v_norm < 1.0:
                    continue

                mx = 0.5 * (x0 + x1)
                my = 0.5 * (y0 + y1)
                s_mid = mx * ux + my * uy
                if s_mid < projection_start or s_mid > projection_end:
                    continue

                n_mid = mx * nx + my * ny
                if abs(n_mid) > float(lateral_gate_m):
                    continue

                traj_is_nearby = True
                total_points += 1
                if total_points >= max_total_points:
                    break

                dot = abs((vx * ux + vy * uy) / max(v_norm, 1e-9))
                if dot < cos_gate:
                    continue

                traj_is_matched = True

                s_for_coverage = min(max(s_mid, 0.0), seg_len)
                bin_idx = int(
                    min(
                        coverage_bin_count - 1,
                        max(0, math.floor(s_for_coverage / bin_size))
                    )
                )
                coverage_bins.add(bin_idx)

                start_s = seg_len * float(center_window_ratio)
                end_s = seg_len * (1.0 - float(center_window_ratio))
                if start_s <= s_mid <= end_s:
                    center_offsets.append(float(n_mid))

            if traj_is_nearby:
                nearby_traj_ids.add(tid)
            if traj_is_matched:
                matched_traj_ids.add(tid)
            if total_points >= max_total_points:
                break

        nearby_count = len(nearby_traj_ids)
        matched_count = len(matched_traj_ids)
        coverage_ratio = float(len(coverage_bins)) / float(max(coverage_bin_count, 1))
        verified_ratio = float(matched_count) / float(max(nearby_count, 1))

        result.update({
            "nearby_traj_count": int(nearby_count),
            "matched_flow_traj_count": int(matched_count),
            "coverage_ratio_along_candidate": float(round(coverage_ratio, 3)),
            "verified_support_ratio": float(round(verified_ratio, 3)),
            "short_connector_mode": bool(short_connector_mode),
            "projection_window_m": [float(round(projection_start, 3)), float(round(projection_end, 3))],
            "coverage_bin_count": int(coverage_bin_count),
            "matched_coverage_bin_count": int(len(coverage_bins)),
            "support_traj_id_count": int(len(support_traj_id_set)),
            "local_query_traj_count": int(len(seen_local_ids)),
            "local_support_traj_count": int(len(local_traj_ids)),
        })

        if nearby_count <= 0:
            result["risk_level"] = "NOT_USED"
            result["risk_reason"] = "no_nearby_traj_support"
            result["decision_stage"] = "directional_support"
            return result

        if nearby_count < int(min_region_support):
            result["risk_level"] = "NOT_USED"
            result["risk_reason"] = "nearby_support_too_sparse"
            result["decision_stage"] = "directional_support"
            return result

        if matched_count <= 0:
            result["risk_level"] = "HIGH"
            result["risk_reason"] = "directional_support_mismatch"
            result["decision_stage"] = "directional_support"
            return result

        if matched_count < min_support_trajs or coverage_ratio < coverage_gate:
            result["risk_level"] = "INSUFFICIENT"
            result["risk_reason"] = "support_insufficient"
            result["decision_stage"] = "directional_support"
            return result

        if verified_ratio < verified_gate:
            result["risk_level"] = "HIGH"
            result["risk_reason"] = "directional_support_mismatch"
            result["decision_stage"] = "directional_support"
            return result

        result["decision_stage"] = "lateral_offset"
        if len(center_offsets) < 12:
            result["risk_level"] = "INSUFFICIENT"
            result["risk_reason"] = "center_offsets_too_sparse"
            return result

        abs_offsets = [abs(x) for x in center_offsets]
        median_abs = float(np.median(abs_offsets))
        mean_signed = float(np.mean(center_offsets))
        result.update({
            "lateral_median_abs_m": float(round(median_abs, 2)),
            "lateral_mean_signed_m": float(round(mean_signed, 2)),
        })

        if median_abs >= float(lateral_median_gate) and abs(mean_signed) >= float(lateral_bias_gate):
            result["risk_level"] = "HIGH" if median_abs >= float(lateral_median_gate) * 1.35 else "MEDIUM"
            result["risk_reason"] = "centerline_lateral_drift"
        else:
            result["risk_level"] = "LOW"
            result["risk_reason"] = "support_consistent"
        return result

    def synthesize_flow_virtual_candidates(
            self,
            base_node,
            dominant_flows,
            flow_vectors,
            road_graph=None,
            existing_candidates=None,
            incoming_vec=None,
            incoming_block_angle_deg=35.0,
            flow_confidence_min=0.30,
            mismatch_angle_deg=20.0,
            flow_align_gate_deg=20.0,
            corridor_half_width_m=8.0,
            bin_size_m=2.0,
            min_bin_support=5,
            max_gap_bins=2,
            min_run_bins=3,
            min_endpoint_m=5.0,
            max_endpoint_m=70.0,
            start_anchor_max_m=12.0,
            dedup_dist_m=6.0,
            redundancy_half_width_m=None,
            redundancy_search_lateral_m=None,
            redundancy_parallel_threshold_deg=None,
            redundancy_min_covered_ratio=None,
            branch_eval_flow_confidence_floor=None,
            branch_min_member_traj_count=None,
            branch_min_support_bins=None,
            branch_min_side_sample_count=None,
    ):
        """
        Build synthetic candidate endpoints from strong traffic flow evidence when
        current geometric candidates do not align with that dominant flow.
        """
        if isinstance(dominant_flows, str) or not dominant_flows:
            return {"candidates": [], "summary": {"reason": "no_flow"}}

        if existing_candidates is None:
            existing_candidates = []

        cos_lat = max(abs(math.cos(math.radians(base_node[1]))), 1e-6)
        synthesized = []
        details = []
        redundant_overlap_skipped = 0
        skipped_counts = {
            "low_flow_confidence": 0,
            "covered_by_existing_candidate": 0,
            "insufficient_continuous_support": 0,
            "blocked_by_incoming_direction": 0,
            "redundant_with_existing_roads": 0,
            "deduplicated_near_existing_candidate": 0,
        }
        skipped_details = []
        incoming_unit = None
        if incoming_vec is not None and len(incoming_vec) >= 2:
            ivx = float(incoming_vec[0]) * cos_lat
            ivy = float(incoming_vec[1])
            inorm = math.sqrt(ivx * ivx + ivy * ivy)
            if inorm > 1e-12:
                incoming_unit = (ivx / inorm, ivy / inorm)
        incoming_cos_gate = math.cos(math.radians(max(0.0, float(incoming_block_angle_deg))))
        redundancy_half_width_m = float(
            redundancy_half_width_m
            if redundancy_half_width_m is not None
            else load_from_config("FLOW_VIRTUAL_REDUNDANCY_HALF_WIDTH_M", 6.0)
        )
        redundancy_search_lateral_m = float(
            redundancy_search_lateral_m
            if redundancy_search_lateral_m is not None
            else load_from_config("FLOW_VIRTUAL_REDUNDANCY_SEARCH_LATERAL_M", 8.0)
        )
        redundancy_parallel_threshold_deg = float(
            redundancy_parallel_threshold_deg
            if redundancy_parallel_threshold_deg is not None
            else load_from_config("FLOW_VIRTUAL_REDUNDANCY_PARALLEL_THRESHOLD_DEG", 12.0)
        )
        redundancy_min_covered_ratio = float(
            redundancy_min_covered_ratio
            if redundancy_min_covered_ratio is not None
            else load_from_config("FLOW_VIRTUAL_REDUNDANCY_MIN_COVERED_RATIO", 0.8)
        )
        branch_eval_flow_confidence_floor = float(
            branch_eval_flow_confidence_floor
            if branch_eval_flow_confidence_floor is not None
            else load_from_config("FLOW_VIRTUAL_BRANCH_EVAL_FLOW_CONFIDENCE_FLOOR", 0.01)
        )
        branch_min_member_traj_count = int(
            branch_min_member_traj_count
            if branch_min_member_traj_count is not None
            else load_from_config("FLOW_VIRTUAL_BRANCH_MIN_MEMBER_TRAJ_COUNT", 30)
        )
        branch_min_support_bins = int(
            branch_min_support_bins
            if branch_min_support_bins is not None
            else load_from_config("FLOW_VIRTUAL_BRANCH_MIN_SUPPORT_BINS", max(min_run_bins + 1, 4))
        )
        branch_min_side_sample_count = int(
            branch_min_side_sample_count
            if branch_min_side_sample_count is not None
            else load_from_config("FLOW_VIRTUAL_BRANCH_MIN_SIDE_SAMPLE_COUNT", min_bin_support * max(min_run_bins + 2, 5))
        )
        center_median_abs_gate_m = float(load_from_config("FLOW_VIRTUAL_CENTER_MEDIAN_ABS_GATE_M", 4.0))
        center_mean_abs_gate_m = float(load_from_config("FLOW_VIRTUAL_CENTER_MEAN_ABS_GATE_M", 4.0))
        max_center_offset_gap_bins = int(load_from_config("FLOW_VIRTUAL_MAX_CENTER_OFFSET_GAP_BINS", 2))
        graph_for_redundancy = road_graph if road_graph is not None else getattr(self.env, "road_graph", None)
        base_incident_fids = set()
        if graph_for_redundancy is not None and base_node in graph_for_redundancy.nodes():
            for _, _, e_data in graph_for_redundancy.edges(base_node, data=True):
                fid = e_data.get("fid")
                if fid is not None:
                    base_incident_fids.add(fid)

        def _is_too_close(pt_lonlat, candidates):
            for c in candidates:
                c_pt = c.get("coordinates", c)
                if not c_pt or len(c_pt) < 2:
                    continue
                if self._point_distance_m(pt_lonlat, c_pt) < dedup_dist_m:
                    return True
            return False

        for flow_idx, flow in enumerate(dominant_flows):
            confidence = float(flow.get("confidence", 0.0))
            flow_member_ids = [int(tid) for tid in (flow.get("member_traj_ids") or [])[:1000]]
            raw_member_traj_count = len(flow.get("member_traj_ids") or [])
            if raw_member_traj_count <= 0:
                try:
                    raw_member_traj_count = int(flow.get("member_traj_count", 0) or 0)
                except (TypeError, ValueError):
                    raw_member_traj_count = len(flow_member_ids)
            passes_primary_confidence = confidence >= flow_confidence_min
            can_evaluate_branch = (
                confidence >= branch_eval_flow_confidence_floor
                and raw_member_traj_count >= branch_min_member_traj_count
            )
            if not passes_primary_confidence and not can_evaluate_branch:
                skipped_counts["low_flow_confidence"] += 1
                skipped_details.append({
                    "flow_idx": int(flow_idx),
                    "reason": "low_flow_confidence",
                    "flow_confidence": float(round(confidence, 3)),
                    "threshold": float(flow_confidence_min),
                    "branch_eval_confidence_floor": float(branch_eval_flow_confidence_floor),
                    "member_traj_count": int(raw_member_traj_count),
                    "branch_min_member_traj_count": int(branch_min_member_traj_count),
                })
                continue

            flow_angle = float(flow.get("dominant_angle", 0.0)) % 180.0
            best_existing_diff = self._best_flow_mismatch_deg(
                base_node,
                existing_candidates + synthesized,
                flow_angle
            )
            if best_existing_diff <= mismatch_angle_deg:
                skipped_counts["covered_by_existing_candidate"] += 1
                skipped_details.append({
                    "flow_idx": int(flow_idx),
                    "reason": "covered_by_existing_candidate",
                    "flow_angle": float(round(flow_angle, 1)),
                    "best_existing_diff": float(round(best_existing_diff, 1)),
                    "threshold": float(mismatch_angle_deg),
                })
                continue

            theta = math.radians(flow_angle)
            ux, uy = math.cos(theta), math.sin(theta)
            nx, ny = -uy, ux

            side_samples = {1: [], -1: []}
            traj_used_count = 0
            traj_sampled_points = 0

            member_traj_ids = flow.get("member_traj_ids") or []
            if member_traj_ids:
                side_samples, traj_used_count, traj_sampled_points = self._collect_flow_side_samples_from_member_trajs(
                    base_node=base_node,
                    member_traj_ids=member_traj_ids,
                    ux=ux,
                    uy=uy,
                    nx=nx,
                    ny=ny,
                    corridor_half_width_m=corridor_half_width_m,
                    max_endpoint_m=max_endpoint_m
                )

            member_segments = flow.get("member_segments") or []
            if member_segments:
                for seg in member_segments:
                    if not seg or len(seg) < 2:
                        continue
                    p0, p1 = seg[0], seg[1]
                    dx = (p1[0] - p0[0]) * cos_lat
                    dy = (p1[1] - p0[1])
                    seg_angle = (math.degrees(math.atan2(dy, dx)) + 360.0) % 180.0
                    if self._axial_angle_diff_deg(seg_angle, flow_angle) > flow_align_gate_deg:
                        continue
                    mx = (p0[0] + p1[0]) * 0.5
                    my = (p0[1] + p1[1]) * 0.5
                    x_m, y_m = self._lonlat_to_local_xy_m((mx, my), base_node, cos_lat=cos_lat)
                    s = x_m * ux + y_m * uy
                    d = x_m * nx + y_m * ny
                    if abs(d) > corridor_half_width_m or abs(s) < 1e-6:
                        continue
                    side = 1 if s > 0 else -1
                    side_samples[side].append((abs(s), d))
            else:
                for item in flow_vectors:
                    try:
                        item_angle = float(item.get("angle", 0.0)) % 180.0
                    except (TypeError, ValueError):
                        continue
                    if self._axial_angle_diff_deg(item_angle, flow_angle) > flow_align_gate_deg:
                        continue
                    seg = item.get("segment")
                    if not seg or len(seg) < 2:
                        continue
                    p0, p1 = seg[0], seg[1]
                    mx = (p0[0] + p1[0]) * 0.5
                    my = (p0[1] + p1[1]) * 0.5
                    x_m, y_m = self._lonlat_to_local_xy_m((mx, my), base_node, cos_lat=cos_lat)
                    s = x_m * ux + y_m * uy
                    d = x_m * nx + y_m * ny
                    if abs(d) > corridor_half_width_m or abs(s) < 1e-6:
                        continue
                    side = 1 if s > 0 else -1
                    side_samples[side].append((abs(s), d))

            for side_sign in (1, -1):
                stats = self._estimate_continuous_support_endpoint_m(
                    side_samples[side_sign],
                    bin_size_m=bin_size_m,
                    min_bin_support=min_bin_support,
                    max_gap_bins=max_gap_bins,
                    min_run_bins=min_run_bins,
                    min_endpoint_m=min_endpoint_m,
                    max_endpoint_m=max_endpoint_m,
                    start_anchor_max_m=start_anchor_max_m,
                    center_median_abs_gate_m=center_median_abs_gate_m,
                    center_mean_abs_gate_m=center_mean_abs_gate_m,
                    max_center_offset_gap_bins=max_center_offset_gap_bins,
                )
                if stats is None:
                    skipped_counts["insufficient_continuous_support"] += 1
                    skipped_details.append({
                        "flow_idx": int(flow_idx),
                        "reason": "insufficient_continuous_support",
                        "flow_angle": float(round(flow_angle, 1)),
                        "side": "positive" if side_sign > 0 else "negative",
                        "side_sample_count": int(len(side_samples[side_sign])),
                        "bin_size_m": float(bin_size_m),
                        "min_bin_support": int(min_bin_support),
                        "min_run_bins": int(min_run_bins),
                        "max_gap_bins": int(max_gap_bins),
                        "start_anchor_max_m": float(start_anchor_max_m),
                        "center_median_abs_gate_m": float(center_median_abs_gate_m),
                        "center_mean_abs_gate_m": float(center_mean_abs_gate_m),
                        "max_center_offset_gap_bins": int(max_center_offset_gap_bins),
                    })
                    continue

                branch_continuity_supported = (
                    stats["support_bins"] >= branch_min_support_bins
                    and len(side_samples[side_sign]) >= branch_min_side_sample_count
                )
                if not passes_primary_confidence and not branch_continuity_supported:
                    skipped_counts["insufficient_continuous_support"] += 1
                    skipped_details.append({
                        "flow_idx": int(flow_idx),
                        "reason": "low_share_branch_without_strong_continuity",
                        "flow_angle": float(round(flow_angle, 1)),
                        "flow_confidence": float(round(confidence, 3)),
                        "side": "positive" if side_sign > 0 else "negative",
                        "member_traj_count": int(raw_member_traj_count),
                        "side_sample_count": int(len(side_samples[side_sign])),
                        "support_bins": int(stats["support_bins"]),
                        "branch_min_support_bins": int(branch_min_support_bins),
                        "branch_min_side_sample_count": int(branch_min_side_sample_count),
                    })
                    continue

                endpoint_m = stats["endpoint_m"]
                x_m = side_sign * endpoint_m * ux
                y_m = side_sign * endpoint_m * uy
                lon, lat = self._local_xy_m_to_lonlat(x_m, y_m, base_node, cos_lat=cos_lat)
                new_pt = (lon, lat)

                if incoming_unit is not None:
                    cvx = (new_pt[0] - base_node[0]) * cos_lat
                    cvy = new_pt[1] - base_node[1]
                    cnorm = math.sqrt(cvx * cvx + cvy * cvy)
                    if cnorm > 1e-12:
                        cux, cuy = cvx / cnorm, cvy / cnorm
                        dot = cux * incoming_unit[0] + cuy * incoming_unit[1]
                        if dot >= incoming_cos_gate:
                            skipped_counts["blocked_by_incoming_direction"] += 1
                            skipped_details.append({
                                "flow_idx": int(flow_idx),
                                "reason": "blocked_by_incoming_direction",
                                "flow_angle": float(round(flow_angle, 1)),
                                "side": "positive" if side_sign > 0 else "negative",
                                "endpoint_m": float(round(endpoint_m, 1)),
                                "candidate_point": [float(new_pt[0]), float(new_pt[1])],
                                "incoming_block_angle_deg": float(incoming_block_angle_deg),
                            })
                            continue

                clip_info = None
                if graph_for_redundancy is not None:
                    candidate_geom = LineString([base_node, new_pt])
                    clip_info = self._clip_candidate_to_first_road_intersection(
                        pair_geom=candidate_geom,
                        graph=graph_for_redundancy,
                        excluded_fids=base_incident_fids,
                        min_clip_distance_m=min_endpoint_m
                    )
                    if clip_info is not None:
                        new_pt = clip_info["point"]
                        endpoint_m = clip_info["distance_m"]
                        lon, lat = new_pt
                        candidate_geom = LineString([base_node, new_pt])
                    candidate_vec = np.array([
                        (new_pt[0] - base_node[0]) * cos_lat,
                        new_pt[1] - base_node[1]
                    ], dtype=float)
                    if self._is_virtual_candidate_redundant_with_roads(
                            pair_geom=candidate_geom,
                            pair_vec=candidate_vec,
                            graph=graph_for_redundancy,
                            corridor_half_width_m=redundancy_half_width_m,
                            nearby_parallel_max_lateral_m=redundancy_search_lateral_m,
                            parallel_threshold=redundancy_parallel_threshold_deg,
                            min_covered_ratio=redundancy_min_covered_ratio,
                            min_edge_length_m=8.0,
                            sample_step_m=1.5,
                            ignore_head_m=2.0,
                            ignore_tail_m=2.0,
                    ):
                        redundant_overlap_skipped += 1
                        skipped_counts["redundant_with_existing_roads"] += 1
                        skipped_details.append({
                            "flow_idx": int(flow_idx),
                            "reason": "redundant_with_existing_roads",
                            "flow_angle": float(round(flow_angle, 1)),
                            "side": "positive" if side_sign > 0 else "negative",
                            "endpoint_m": float(round(endpoint_m, 1)),
                            "candidate_point": [float(new_pt[0]), float(new_pt[1])],
                            "clipped_to_road_intersection": bool(clip_info is not None),
                            "clip_intersection_fid": clip_info.get("fid") if clip_info is not None else None,
                            "redundancy_half_width_m": float(redundancy_half_width_m),
                            "redundancy_search_lateral_m": float(redundancy_search_lateral_m),
                            "redundancy_min_covered_ratio": float(redundancy_min_covered_ratio),
                        })
                        continue

                if _is_too_close(new_pt, existing_candidates) or _is_too_close(new_pt, synthesized):
                    skipped_counts["deduplicated_near_existing_candidate"] += 1
                    skipped_details.append({
                        "flow_idx": int(flow_idx),
                        "reason": "deduplicated_near_existing_candidate",
                        "flow_angle": float(round(flow_angle, 1)),
                        "side": "positive" if side_sign > 0 else "negative",
                        "endpoint_m": float(round(endpoint_m, 1)),
                        "candidate_point": [float(new_pt[0]), float(new_pt[1])],
                        "dedup_dist_m": float(dedup_dist_m),
                    })
                    continue

                synthesized.append({
                    "coordinates": [float(lon), float(lat)],
                    "distance_m": float(endpoint_m),
                    "candidate_origin": "flow_virtual",
                    "support_traj_ids": flow_member_ids,
                    "virtual_link_info": {
                        "synthetic": True,
                        "flow_idx": int(flow_idx),
                        "flow_angle": float(round(flow_angle, 1)),
                        "flow_confidence": float(confidence),
                        "confidence_gate": "primary" if passes_primary_confidence else "branch_continuity_support",
                        "member_traj_count": int(raw_member_traj_count),
                        "side": "positive" if side_sign > 0 else "negative",
                        "bin_support": int(stats["support_bins"]),
                        "support_traj_count": len(flow_member_ids),
                        "center_median_abs_gate_m": float(center_median_abs_gate_m),
                        "center_mean_abs_gate_m": float(center_mean_abs_gate_m),
                        "max_center_offset_gap_bins": int(max_center_offset_gap_bins),
                        "clipped_to_road_intersection": bool(clip_info is not None),
                        "clip_intersection_fid": clip_info.get("fid") if clip_info is not None else None
                    }
                })
                details.append({
                    "flow_idx": int(flow_idx),
                    "flow_angle": float(round(flow_angle, 1)),
                    "flow_confidence": float(confidence),
                    "confidence_gate": "primary" if passes_primary_confidence else "branch_continuity_support",
                    "member_traj_count": int(raw_member_traj_count),
                    "side": "positive" if side_sign > 0 else "negative",
                    "endpoint_m": float(round(endpoint_m, 1)),
                    "best_existing_diff": float(round(best_existing_diff, 1)),
                    "support_bins": int(stats["support_bins"]),
                    "traj_used_count": int(traj_used_count),
                    "traj_sampled_points": int(traj_sampled_points),
                    "side_sample_count": int(len(side_samples[1]) + len(side_samples[-1])),
                    "clipped_to_road_intersection": bool(clip_info is not None),
                    "clip_intersection_fid": clip_info.get("fid") if clip_info is not None else None
                })

        return {
            "candidates": synthesized,
            "summary": {
                "generated_count": len(synthesized),
                "redundant_overlap_skipped": int(redundant_overlap_skipped),
                "skipped_counts": skipped_counts,
                "skipped_details": skipped_details[:20],
                "details": details
            }
        }

    def _internal_cluster_flows_peak(
            self,
            vector_list,
            bin_size_deg=2.0,
            smooth_sigma_deg=6.0,
            min_peak_separation_deg=20.0,
            min_peak_bin_count=2,
            max_assign_gap_deg=30.0,
            max_peaks=4
    ):
        """
        Peak-based clustering for axial directions.
        Steps:
        1) Build axial-angle histogram (0~180)
        2) Circular smooth on histogram
        3) Detect local peaks with non-maximum suppression
        4) Assign each vector to nearest peak by axial angle distance
        """
        if not vector_list:
            return []

        # Robustly parse angles to avoid propagating invalid values into numpy kernels.
        valid_entries = []
        for idx, v in enumerate(vector_list):
            try:
                a = float(v.get('angle', float('nan'))) % 180.0
            except (TypeError, ValueError):
                continue
            if not np.isfinite(a):
                continue
            valid_entries.append((idx, a))

        if len(valid_entries) < 2:
            return []

        valid_indices = [x[0] for x in valid_entries]
        axial_angles = np.array([x[1] for x in valid_entries], dtype=float)

        try:
            bin_size_deg = float(bin_size_deg)
        except (TypeError, ValueError):
            bin_size_deg = 2.0
        if not np.isfinite(bin_size_deg) or bin_size_deg <= 0:
            bin_size_deg = 2.0
        bin_size_deg = max(0.5, bin_size_deg)
        n_bins = max(18, int(round(180.0 / bin_size_deg)))
        bin_size_deg = 180.0 / n_bins

        hist, edges = np.histogram(axial_angles, bins=n_bins, range=(0.0, 180.0))
        centers = (edges[:-1] + edges[1:]) * 0.5

        try:
            smooth_sigma_deg = float(smooth_sigma_deg)
        except (TypeError, ValueError):
            smooth_sigma_deg = 6.0
        if not np.isfinite(smooth_sigma_deg) or smooth_sigma_deg <= 0:
            smooth_sigma_deg = 6.0
        smooth_sigma_deg = max(0.1, smooth_sigma_deg)
        radius_bins = int(max(1, math.ceil(3.0 * smooth_sigma_deg / bin_size_deg)))
        offsets = np.arange(-radius_bins, radius_bins + 1)
        kernel = np.exp(-0.5 * ((offsets * bin_size_deg) / smooth_sigma_deg) ** 2)
        kernel = kernel / np.sum(kernel)
        smooth = np.zeros_like(hist, dtype=float)
        for off, w in zip(offsets, kernel):
            smooth += w * np.roll(hist, off)

        peak_candidates = []
        for i in range(n_bins):
            prev_i = (i - 1) % n_bins
            next_i = (i + 1) % n_bins
            is_local_max = (smooth[i] > smooth[prev_i]) and (smooth[i] >= smooth[next_i])
            if not is_local_max:
                continue
            if hist[i] < int(min_peak_bin_count):
                continue
            peak_candidates.append((i, float(smooth[i]), int(hist[i])))

        if not peak_candidates:
            i = int(np.argmax(hist))
            peak_candidates = [(i, float(smooth[i]), int(hist[i]))]

        peak_candidates.sort(key=lambda x: (x[1], x[2]), reverse=True)
        selected_peak_indices = []
        for i, _, _ in peak_candidates:
            c = float(centers[i])
            conflict = False
            for j in selected_peak_indices:
                c2 = float(centers[j])
                if self._axial_angle_diff_deg(c, c2) < min_peak_separation_deg:
                    conflict = True
                    break
            if conflict:
                continue
            selected_peak_indices.append(i)
            if len(selected_peak_indices) >= int(max_peaks):
                break

        if not selected_peak_indices:
            selected_peak_indices = [int(np.argmax(hist))]

        peak_angles = [float(centers[i]) for i in selected_peak_indices]

        assignments = {k: [] for k in range(len(peak_angles))}
        for idx, a in enumerate(axial_angles):
            diffs = [self._axial_angle_diff_deg(a, p) for p in peak_angles]
            best_k = int(np.argmin(diffs))
            if diffs[best_k] <= max_assign_gap_deg:
                assignments[best_k].append(idx)

        results = []
        total_count = len(vector_list)
        for k, cluster_idx in assignments.items():
            if len(cluster_idx) < 2:
                continue

            two_theta = np.radians(axial_angles[cluster_idx] * 2.0)
            avg_x = float(np.mean(np.cos(two_theta)))
            avg_y = float(np.mean(np.sin(two_theta)))
            norm = math.sqrt(avg_x ** 2 + avg_y ** 2)
            if norm < 1e-8:
                continue
            avg_angle = (math.degrees(math.atan2(avg_y, avg_x)) / 2.0 + 180.0) % 180.0
            rep_x = math.cos(math.radians(avg_angle))
            rep_y = math.sin(math.radians(avg_angle))

            best_by_tid = {}
            for local_i in cluster_idx:
                item = vector_list[valid_indices[local_i]]
                tid = item.get('id')
                if tid is None:
                    continue
                prev = best_by_tid.get(tid)
                if prev is None or item.get('mid_dist2', float('inf')) < prev.get('mid_dist2', float('inf')):
                    best_by_tid[tid] = item

            member_ids = list(best_by_tid.keys())
            member_segments = [
                best_by_tid[tid].get('segment')
                for tid in member_ids
                if best_by_tid[tid].get('segment') is not None
            ]

            results.append({
                'dominant_angle': round(avg_angle, 1),
                'representative_vec': (rep_x, rep_y),
                'flow_count': len(cluster_idx),
                'confidence': round(len(cluster_idx) / total_count, 2),
                'member_traj_ids': member_ids,
                'member_segments': member_segments
            })

        return sorted(results, key=lambda x: x['flow_count'], reverse=True)

    def get_candidate_flow_alignment(self, base_node, candidate_node, dominant_flows):
        """Compare the candidate direction with the trajectory clusters and report the supporting share."""
        if isinstance(dominant_flows, str) or not dominant_flows:
            return "No data", 0.0, 0.0, -1

        cos_lat = math.cos(math.radians(base_node[1]))

        dx = (candidate_node[0] - base_node[0]) * cos_lat
        dy = candidate_node[1] - base_node[1]

        cand_angle = (math.degrees(math.atan2(dy, dx)) + 360) % 180  # Compare axes modulo 180 degrees.

        min_axial_diff = 90
        best_flow_idx = -1

        for i, flow in enumerate(dominant_flows):
            diff = abs(cand_angle - flow['dominant_angle'])
            if diff > 90: diff = 180 - diff

            if diff < min_axial_diff:
                min_axial_diff = diff
                best_flow_idx = i

        match_flow = dominant_flows[best_flow_idx]
        flow_ratio = match_flow['confidence']

        if min_axial_diff < 15:
            # Combine direction error with trajectory support.
            if flow_ratio > 0.4:
                rating = "PERFECT (Major Flow)"
            elif flow_ratio > 0.1:
                rating = "GOOD (Branch Flow)"
            else:
                rating = "FAIR (Minor Evidence)"
        elif min_axial_diff < 35:
            rating = "FAIR"
        else:
            rating = "POOR/CONFLICT"

        return rating, round(min_axial_diff, 1), round(flow_ratio * 100, 1), best_flow_idx

    def get_geometric_turn_angle(self, f_coords, base_coords, cand_coords):
        """Measure the angle between the incoming and proposed links. A straight extension is zero degrees."""
        lat_rad = math.radians(base_coords[1])
        cos_lat = math.cos(lat_rad)

        v_in = ((base_coords[0] - f_coords[0]) * cos_lat, base_coords[1] - f_coords[1])
        v_out = ((cand_coords[0] - base_coords[0]) * cos_lat, cand_coords[1] - base_coords[1])

        dot_product = v_in[0] * v_out[0] + v_in[1] * v_out[1]
        mag_in = math.sqrt(v_in[0] ** 2 + v_in[1] ** 2)
        mag_out = math.sqrt(v_out[0] ** 2 + v_out[1] ** 2)

        if mag_in == 0 or mag_out == 0:
            return 0.0

        cos_theta = dot_product / (mag_in * mag_out)
        # Clamp the cosine before taking the inverse.
        cos_theta = max(-1.0, min(1.0, cos_theta))

        angle_rad = math.acos(cos_theta)
        angle_deg = math.degrees(angle_rad)

        return round(angle_deg, 1)
