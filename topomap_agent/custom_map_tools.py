import logging
from utils.node_parallel import ordered_prepared_results
import os
import math
from pathlib import Path
from typing import Any, Optional
import re
import json
import numpy as np
import networkx as nx
from scipy.spatial.distance import pdist, squareform
from scipy.cluster.hierarchy import linkage, fcluster
from utils.utils import haversine_distance, visualize_node_clusters
from utils.read_config import (
    coords_to_key,
    get_traj_usage_mode,
    is_flow_virtual_candidate_enabled,
    is_traj_flow_enabled,
    load_from_config,
    save_to_config,
)
from topology_construction.link_generation import LinkGenerator
from shapely.geometry import Point, LineString
from shapely.ops import nearest_points, unary_union, polygonize
from collections import defaultdict
import traceback
from utils.cycle_path_selection import canonical_edge_key, select_cycle_anchor_paths

_log = logging.getLogger(__name__)


def prompts(name, description):
    def decorator(func) -> Any:
        func.name = name
        func.description = description
        return func

    return decorator


def _config_bool_value(key, default=False):
    raw = load_from_config(key, default)
    if isinstance(raw, bool):
        return raw
    if raw is None:
        return bool(default)
    if isinstance(raw, (int, float)):
        return bool(raw)
    return str(raw).strip().lower() in {"1", "true", "yes", "y", "on"}


def _config_float_value(key, default):
    raw = load_from_config(key, default)
    try:
        return float(raw)
    except Exception:
        return float(default)


def _parse_global_bound():
    rs_img = load_from_config("RS_IMG", {})
    if not isinstance(rs_img, dict):
        return None
    raw = rs_img.get("global_bound")
    if raw is None:
        return None
    if isinstance(raw, str):
        parts = [p.strip() for p in raw.split(",") if p.strip()]
    elif isinstance(raw, (list, tuple)):
        parts = list(raw)
    else:
        return None
    if len(parts) != 4:
        return None
    try:
        return tuple(float(x) for x in parts)
    except Exception:
        return None


def _base_node_boundary_distance_m(base_node):
    bounds = _parse_global_bound()
    if not bounds or not base_node or len(base_node) < 2:
        return None
    min_lon, max_lon, min_lat, max_lat = bounds
    lon, lat = float(base_node[0]), float(base_node[1])
    distances = [
        haversine_distance(lon, lat, min_lon, lat),
        haversine_distance(lon, lat, max_lon, lat),
        haversine_distance(lon, lat, lon, min_lat),
        haversine_distance(lon, lat, lon, max_lat),
    ]
    return min(distances)


def _should_skip_boundary_base_node(base_node):
    if not _config_bool_value("SKIP_BOUNDARY_BASE_NODES", True):
        return False, None, None
    threshold_m = _config_float_value("BOUNDARY_BASE_NODE_BUFFER_M", 15.0)
    if threshold_m <= 0:
        return False, None, threshold_m
    distance_m = _base_node_boundary_distance_m(base_node)
    if distance_m is None:
        return False, None, threshold_m
    return distance_m < threshold_m, distance_m, threshold_m


_COMPACT_FLOW_REPORT_KEYS = (
    "turn_angle",
    "turn_angle_value",
    "flow_deviation",
    "flow_deviation_value",
    "trajectory_support_verdict",
    "trajectory_support_reason",
    "flow_support_ratio_effective",
    "flow_support_ratio_effective_value",
    "flow_borrowed_support_risk",
    "flow_borrowed_support_reason",
    "flow_support_coverage_ratio",
    "flow_support_verified_ratio",
    "flow_reliability",
    "flow_quality_note",
    "flow_numeric_enabled",
)

_COMPACT_VIRTUAL_INFO_KEYS = (
    "synthetic",
    "target_type",
    "origin",
    "side",
    "flow_idx",
    "flow_angle",
    "flow_confidence",
    "bin_support",
    "run_span_m",
    "endpoint_dist_m",
    "target_segment",
    "split_edge_idx",
    "split_edge_offset",
    "gap_m",
    "extension_angle_deg",
    "perpendicular_error_deg",
    "target_fid",
    "matched_existing_candidate",
)


def _as_coord_list(value):
    if value is None:
        return None
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, (tuple, list)) and len(value) >= 2:
        try:
            return [float(value[0]), float(value[1])]
        except Exception:
            return None
    return None


def _compact_flow_report(report):
    if not isinstance(report, dict):
        return {}
    compact = {}
    for k in _COMPACT_FLOW_REPORT_KEYS:
        if k in report:
            compact[k] = report.get(k)
    return compact


def _compact_virtual_link_info(info):
    if not isinstance(info, dict):
        return {}
    compact = {}
    for k in _COMPACT_VIRTUAL_INFO_KEYS:
        if k in info:
            compact[k] = info.get(k)
    return compact


def _compact_proposal_for_config(proposal):
    if not isinstance(proposal, dict):
        return proposal

    compact = {}
    for k in (
        "cluster_id",
        "base_type",
        "proposal_type",
        "suggested_action_input",
        "visual_reasoning",
        "candidate_origin",
        "evidence",
        "source_links",
    ):
        if k in proposal:
            compact[k] = proposal.get(k)

    base_node = _as_coord_list(proposal.get("base_node"))
    target_node = _as_coord_list(proposal.get("target_node"))
    if base_node is not None:
        compact["base_node"] = base_node
    if target_node is not None:
        compact["target_node"] = target_node

    if is_traj_flow_enabled():
        flow_report = proposal.get("flow_report")
        if not isinstance(flow_report, dict):
            flow_report = proposal.get("report")
        compact_report = _compact_flow_report(flow_report)
        if compact_report:
            compact["flow_report"] = compact_report

    virtual_info = _compact_virtual_link_info(proposal.get("virtual_link_info"))
    if virtual_info:
        compact["virtual_link_info"] = virtual_info

    return compact


def _compact_proposals_for_config(proposals):
    if not isinstance(proposals, list):
        return []
    return [_compact_proposal_for_config(p) for p in proposals]


def _compact_virtual_candidates_for_config(candidates):
    if not isinstance(candidates, list):
        return []
    compact = []
    for cand in candidates:
        if not isinstance(cand, dict):
            continue
        item = {
            "coordinates": _as_coord_list(cand.get("coordinates")),
            "distance_m": cand.get("distance_m"),
            "candidate_origin": cand.get("candidate_origin", "flow_virtual"),
            "virtual_link_info": _compact_virtual_link_info(cand.get("virtual_link_info")),
        }
        if is_traj_flow_enabled():
            report = _compact_flow_report(cand.get("report", {}))
            if report:
                item["flow_report"] = report
        compact.append(item)
    return compact


class GetBaseNodes:
    def __init__(self, env):
        self.env = env

    def _should_reuse_cached_base_nodes(self, action_input):
        raw_flag = load_from_config("REUSE_BASE_NODES_CLUSTER", False)
        if isinstance(raw_flag, str):
            config_enabled = raw_flag.strip().lower() in {"1", "true", "yes", "y", "on"}
        else:
            config_enabled = bool(raw_flag)

        text = str(action_input or "").strip().lower()
        input_enabled = text in {"reuse", "cache", "cached", "skip", "reuse_cache"}
        return config_enabled or input_enabled

    def _load_cached_base_nodes_result(self):
        clusters = load_from_config("BASENODES_CLUSTER", {})
        records = load_from_config("BASE_NODE_RECORDS", {})
        result = load_from_config("BASE_NODES_RESULT", {})

        if not isinstance(clusters, dict) or not clusters or not isinstance(records, dict) or not records or not isinstance(result, dict) or not result:
            seeded, seed_error = self._seed_cached_base_nodes_from_state_file()
            if seeded:
                clusters = load_from_config("BASENODES_CLUSTER", {})
                records = load_from_config("BASE_NODE_RECORDS", {})
                result = load_from_config("BASE_NODES_RESULT", {})
            elif seed_error:
                print(f"[GetBaseNodes] External base-node cache unavailable: {seed_error}")

        if not isinstance(clusters, dict) or not clusters:
            return None, "BASENODES_CLUSTER is empty or invalid"
        if not isinstance(records, dict) or not records:
            return None, "BASE_NODE_RECORDS is empty or invalid"
        if not isinstance(result, dict) or not result:
            return None, "BASE_NODES_RESULT is empty or invalid"

        cached = dict(result)
        explanation = dict(cached.get("explanation") or {})
        explanation["cache_hit"] = True
        explanation["cache_source"] = "config:BASENODES_CLUSTER,BASE_NODE_RECORDS,BASE_NODES_RESULT"
        explanation["note"] = (
            "Reused cached base-node clusters. No base-node detection or visualization was rerun."
        )
        cached["explanation"] = explanation
        cached["cache_hit"] = True
        return cached, None

    def _seed_cached_base_nodes_from_state_file(self):
        path_value = self._resolve_resume_run_case_state_path()
        path_text = str(path_value or "").strip().strip("\"'")
        if not path_text:
            return False, None

        path = Path(path_text)
        if not path.is_absolute():
            path = Path.cwd() / path
        if not path.exists():
            return False, f"{path} does not exist"

        try:
            with open(path, "r", encoding="utf-8") as f:
                state = json.load(f) or {}
        except Exception as e:
            return False, f"failed to read {path}: {e}"

        base_nodes = state.get("base_nodes") if isinstance(state.get("base_nodes"), dict) else {}
        clusters = base_nodes.get("basenodes_cluster") or state.get("BASENODES_CLUSTER")
        records = base_nodes.get("base_node_records") or state.get("BASE_NODE_RECORDS")
        result = base_nodes.get("base_nodes_result") or state.get("BASE_NODES_RESULT")

        if not isinstance(clusters, dict) or not clusters:
            return False, "external BASENODES_CLUSTER is empty or invalid"
        if not isinstance(records, dict) or not records:
            return False, "external BASE_NODE_RECORDS is empty or invalid"
        if not isinstance(result, dict) or not result:
            return False, "external BASE_NODES_RESULT is empty or invalid"

        save_to_config("BASENODES_CLUSTER", clusters)
        save_to_config("BASE_NODE_RECORDS", records)
        save_to_config("BASE_NODES_RESULT", result)
        for key, json_key in (
            ("BASE_NODES_DEAD_END", "base_nodes_dead_end"),
            ("BASE_NODES_NEAR_MISS", "base_nodes_near_miss"),
            ("BASE_NODES_FLOW_BREAK", "base_nodes_flow_break"),
        ):
            value = base_nodes.get(json_key) or state.get(key)
            if value is not None:
                save_to_config(key, value)
        print(f"[GetBaseNodes] Seeded base-node cache from {path}")
        return True, None

    def _resolve_resume_run_case_state_path(self):
        resume_ref = str(load_from_config("PREPROCESS_RESUME_SHP", "") or "").strip().strip("\"'")
        if not resume_ref or resume_ref.lower().endswith(".shp"):
            return ""
        candidate = Path(resume_ref)
        if not candidate.is_absolute():
            direct = Path(resume_ref)
            output_relative = Path("./topomap_environment/output") / resume_ref
            candidate = direct if direct.exists() else output_relative
        case_state_path = candidate / "case_state.json"
        return str(case_state_path) if case_state_path.exists() else ""

    def _get_base_node_output_dir(self):
        exp_out_dir = load_from_config("EXP_OUTPUT_DIR", "./topomap_environment/output")
        out_dir = os.path.join(exp_out_dir, "01_preprocess", "base_nodes")
        os.makedirs(out_dir, exist_ok=True)
        return out_dir

    @prompts(
        name="Get Base Nodes",
        description=(
                "Collect base nodes for map repair. "
                "Includes dead-end gap, near-miss endpoint, and optionally flow-break signals when TRAJ_USAGE_MODE=flow. "
                "No action input is required (Action Input: 'None')."
        )
    )
    def inference(self, action_input) -> str:
        try:
            use_traj_flow = is_traj_flow_enabled()

            if self._should_reuse_cached_base_nodes(action_input):
                cached_result, cache_error = self._load_cached_base_nodes_result()
                if cached_result is not None:
                    print(
                        "[GetBaseNodes] Reusing cached base-node clusters "
                        "(REUSE_BASE_NODES_CLUSTER enabled)."
                    )
                    return json.dumps(cached_result, ensure_ascii=False, indent=2)
                print(f"[GetBaseNodes] Cache reuse requested but unavailable: {cache_error}. Recomputing.")

            seed_output_dir = os.path.join(self._get_base_node_output_dir(), "trajectory_seed_discovery")
            seed_result = self.env.seed_trajectory_only_segments_before_base_node_search(
                output_dir=seed_output_dir,
                force_enabled=False,
            )
            if isinstance(seed_result, dict):
                seed_summary = seed_result.get("summary", {}) or {}
                print(
                    "[GetBaseNodes] trajectory seed discovery: "
                    f"status={seed_result.get('status')}, "
                    f"inserted={seed_summary.get('inserted_seed_count', 0)}, "
                    f"selected={seed_summary.get('selected_seed_count', 0)}, "
                    f"reason={seed_result.get('reason', '')}"
                )

            dead_end_records = self.env.get_dead_end_node_records()
            near_miss_records = self.env.get_near_miss_endpoint_records()
            flow_break_records = self.env.get_flow_break_records() if use_traj_flow else []
            if not use_traj_flow:
                print("[GetBaseNodes] trajectory flow disabled; skip flow-break base nodes.")

            dead_end_nodes = [tuple(item["node"]) for item in dead_end_records]
            near_miss_nodes = [tuple(item["node"]) for item in near_miss_records]
            flow_break_nodes = [tuple(item["node"]) for item in flow_break_records]

            all_records = dead_end_records + near_miss_records + flow_break_records
            record_map = {}
            for record in all_records:
                key = coords_to_key(record["node"])
                record_map[key] = record

            merged_nodes = self._merge_unique_nodes(
                dead_end_nodes + near_miss_nodes + flow_break_nodes
            )
            clusters = self._cluster_nodes(merged_nodes, threshold=0.0025)

            total_count = len(merged_nodes)
            current_batch = merged_nodes[:]
            simple_list = [list(node) for node in current_batch]
            print(
                f"[GetBaseNodes] total={len(current_batch)}, "
                f"dead_end={len(dead_end_nodes)}, "
                f"near_miss_endpoint={len(near_miss_nodes)}, "
                f"flow_break={len(flow_break_nodes)}"
            )

            save_to_config('BASENODES_CLUSTER', clusters)
            save_to_config("BASE_NODES_DEAD_END", dead_end_records)
            save_to_config("BASE_NODES_NEAR_MISS", near_miss_records)
            save_to_config("BASE_NODES_FLOW_BREAK", flow_break_records)
            save_to_config("BASE_NODE_RECORDS", record_map)

            summary = []
            cluster_ids = sorted(list(clusters.keys()), key=lambda x: int(x))
            for cid in cluster_ids[:5]:
                nodes = clusters[cid]
                summary.append(f"Cluster_ID {cid}: {len(nodes)} nodes")
            if len(cluster_ids) > 5:
                summary.append(f"... and {len(cluster_ids) - 5} more clusters.")

            total_clusters = len(clusters)
            out_dir = self._get_base_node_output_dir()
            if clusters:
                cluster_vis_path = visualize_node_clusters(clusters, save_dir=out_dir)
            else:
                cluster_vis_path = None

            typed_vis_path = self.visualize_base_nodes_by_type(
                dead_end_nodes=dead_end_nodes,
                near_miss_nodes=near_miss_nodes,
                flow_break_nodes=flow_break_nodes,
                output_path=os.path.join(out_dir, "base_nodes_three_types.png"),
            )

            formatted_result = {
                "base_nodes": simple_list,
                "base_node_records": all_records,
                "total_found": total_count,
                "total_clusters": total_clusters,
                "cluster_ids": cluster_ids,
                "cluster_list": summary,
                "showing_top": len(current_batch),
                "breakdown": {
                    "dead_end_gap": len(dead_end_nodes),
                    "near_miss_endpoint": len(near_miss_nodes),
                    "flow_break": len(flow_break_nodes),
                },
                "result_json_path": os.path.join(out_dir, "base_nodes_result.json"),
                "cluster_visualization_path": cluster_vis_path,
                "typed_visualization_path": typed_vis_path,
                "explanation": {
                    "note": "Base nodes include dead-end and near-miss endpoint signals; flow-break signals are included only when TRAJ_USAGE_MODE=flow.",
                    "next_step": f"Found {total_clusters} clusters. Analyze each cluster in order."
                }
            }
            save_to_config("BASE_NODES_RESULT", formatted_result)
            json_path = os.path.join(out_dir, "base_nodes_result.json")
            with open(json_path, "w", encoding="utf-8") as f:
                json.dump(formatted_result, f, ensure_ascii=False, indent=2)

            return json.dumps(formatted_result, ensure_ascii=False, indent=2)
        except Exception as e:
            traceback.print_exc()
            return json.dumps({
                "error": str(e),
                "error_type": e.__class__.__name__,
                "traceback": traceback.format_exc(),
            }, ensure_ascii=False)

    def _merge_unique_nodes(self, nodes, tol_m=1.5):
        merged = []
        for node in nodes:
            keep = True
            for m in merged:
                if haversine_distance(float(node[0]), float(node[1]), float(m[0]), float(m[1])) <= tol_m:
                    keep = False
                    break
            if keep:
                merged.append((float(node[0]), float(node[1])))
        return merged

    def visualize_base_nodes_by_type(
        self,
        dead_end_nodes,
        near_miss_nodes,
        flow_break_nodes,
        output_path=None,
    ):
        """
        Visualize three base-node types with different colors.
        """
        try:
            import matplotlib.pyplot as plt
        except Exception as e:
            return f"visualization_skipped: matplotlib unavailable ({e})"

        road_graph = self.env.get_road_graph()
        if road_graph is None:
            return "visualization_skipped: road_graph is None"

        def _dedup(nodes):
            out = []
            seen = set()
            for n in nodes or []:
                k = coords_to_key(n)
                if k in seen:
                    continue
                seen.add(k)
                out.append((float(n[0]), float(n[1])))
            return out

        dead = _dedup(dead_end_nodes)
        near_miss = _dedup(near_miss_nodes)
        flow = _dedup(flow_break_nodes)

        # Make classes mutually exclusive for clearer legend counts:
        # dead_end > near_miss_endpoint > flow_break.
        dead_keys = {coords_to_key(n) for n in dead}
        near_miss = [n for n in near_miss if coords_to_key(n) not in dead_keys]
        near_keys = {coords_to_key(n) for n in near_miss}
        flow = [n for n in flow if coords_to_key(n) not in dead_keys and coords_to_key(n) not in near_keys]

        if output_path is None:
            out_dir = os.path.join("topomap_environment", "output")
            os.makedirs(out_dir, exist_ok=True)
            output_path = os.path.join(out_dir, "base_nodes_three_types.png")

        fig, ax = plt.subplots(figsize=(12, 10), dpi=180)

        for u, v in road_graph.edges():
            ax.plot(
                [float(u[0]), float(v[0])],
                [float(u[1]), float(v[1])],
                color="lightgray",
                linewidth=0.6,
                alpha=0.55,
                zorder=1,
            )

        def _scatter(nodes, color, label, marker):
            xs = [n[0] for n in nodes] if nodes else []
            ys = [n[1] for n in nodes] if nodes else []
            ax.scatter(
                xs,
                ys,
                s=26,
                c=color,
                marker=marker,
                label=f"{label} ({len(nodes)})",
                edgecolors="black",
                linewidths=0.25,
                alpha=0.95,
                zorder=3,
            )

        _scatter(dead, color="#e41a1c", label="dead_end_gap", marker="o")
        _scatter(near_miss, color="#377eb8", label="near_miss_endpoint", marker="^")
        _scatter(flow, color="#ff7f00", label="flow_break", marker="s")

        ax.set_title("Base Nodes By Type")
        ax.set_xlabel("Longitude")
        ax.set_ylabel("Latitude")
        ax.grid(alpha=0.2, linestyle="--")
        ax.legend(loc="lower right", frameon=True)
        ax.set_aspect("equal", adjustable="box")

        fig.tight_layout()
        fig.savefig(output_path, bbox_inches="tight")
        plt.close(fig)
        return output_path

    def _cluster_nodes(self, nodes, threshold):
        """Group nearby nodes using hierarchical clustering."""
        if len(nodes) == 0:
            return {}
        if len(nodes) < 2:
            return {"1": nodes}

        # Use the same units for the threshold and pairwise distances.
        coords = np.array(nodes)
        dist_matrix = pdist(coords)
        link_matrix = linkage(dist_matrix, method='complete')
        labels = fcluster(link_matrix, t=threshold, criterion='distance')

        clusters = {}
        for idx, label in enumerate(labels):
            label_str = str(label)
            if label_str not in clusters:
                clusters[label_str] = []
            clusters[label_str].append([float(x) for x in nodes[idx]])
        return clusters

    
class AnalyzeClusterConnections:
    def __init__(self, env, vision_llm):
        self.env = env
        self.vision_llm = vision_llm
        self.link_generator = LinkGenerator(radius=100.0)

    @prompts(
        name="Analyze Cluster Connections",
        description=(
                "分析指定 Cluster ID 内的节点连接方案。"
                "输入参数：Cluster ID (例如 '1')。"
                "该工具会结合几何计算和视觉模型，返回该区域内**推荐的**连接建议。"
                "注意：此工具**不会**修改地图，只返回建议。"
        )
    )
    def inference(self, cluster_id_str: str) -> str:
        # Fetch the current graph after preprocessing.
        current_road_graph = self.env.get_road_graph()

        all_clusters = load_from_config('BASENODES_CLUSTER', {})
        base_node_records = load_from_config('BASE_NODE_RECORDS', {})
        all_rejects_config = load_from_config('REJECTED_CONNECTIONS', {})
        cluster_id = str(cluster_id_str).strip()
        approved_nodes_raw = load_from_config('APPROVED_BASE_NODES', [])
        approved_keys = [coords_to_key(node) for node in approved_nodes_raw]
        if cluster_id not in all_clusters:
            return json.dumps({"error": f"Cluster ID {cluster_id} not found."}, ensure_ascii=False)

        nodes_in_cluster = all_clusters[cluster_id]
        cluster_rejects = all_rejects_config.get(cluster_id, {})
        print(f"\n[AnalyzeTool] Analyzing Cluster {cluster_id} with {len(nodes_in_cluster)} nodes. Found rejection rules for {len(cluster_rejects)} base nodes.")

        learned_rules = load_from_config('GLOBAL_REFLEXION_RULES', [])

        proposals = []
        skipped_count = 0
        workers = int(load_from_config("NODE_ANALYSIS_WORKERS", 1))
        _log.debug(f"[Node Parallel] workers={workers}; serial preparation, ordered merge")
        def prepare_nodes():
            nonlocal skipped_count
            for base_node in nodes_in_cluster:
                # Skip nodes approved in earlier trials.
                base_key = coords_to_key(base_node)
                boundary_skip, boundary_dist_m, boundary_threshold_m = _should_skip_boundary_base_node(base_node)
                if boundary_skip:
                    skipped_count += 1
                    _log.debug(
                        f"   -> Node {base_key} near AOI boundary. Skipping "
                        f"(dist={boundary_dist_m:.1f}m, threshold={boundary_threshold_m:.1f}m)."
                    )
                    continue
                if base_key in approved_keys:
                    _log.debug(f"   -> Node {base_key} already approved. Skipping.")
                    continue

                # Exclude only previously rejected targets for this node.
                base_key = coords_to_key(base_node)
                specific_excluded_targets = cluster_rejects.get(base_key, [])
                if specific_excluded_targets:
                    _log.debug(f"\n   -> Node {base_key} has {len(specific_excluded_targets)} excluded targets.")
                else:
                    _log.debug(f"\n   -> Node {base_key} has no excluded targets.")

                base_record = base_node_records.get(base_key, {})
                if base_record:
                    _log.debug(f"      [BaseType] {base_record.get('type', 'unknown')}")

                result = self.env.process_single_candidate_node(
                    self.vision_llm,
                    current_road_graph,
                    self.link_generator,
                    base_node,
                    learned_rules,
                    mode="montage",
                    excluded_targets=specific_excluded_targets,
                    base_record=base_record,
                    defer_decision=workers > 1,
                )

                yield base_record, result

        for base_record, result in ordered_prepared_results(prepare_nodes(), workers):
            if result.get("status") == "success":
                base_n = [float(x) for x in result["base_node"]]

                # A seed may propose multiple connections.
                selected_items = result.get("selected_candidates", [])
                if not selected_items and isinstance(result.get("best_candidate"), dict):
                    best_candidate = result["best_candidate"]
                    selected_items = [{
                        "id": best_candidate.get("id", 0),
                        "coordinates": best_candidate.get("coordinates"),
                        "visual_color": best_candidate.get("visual_color", "orange"),
                        "candidate_origin": best_candidate.get("candidate_origin", "real"),
                        "virtual_link_info": best_candidate.get("virtual_link_info"),
                        "report": best_candidate.get("report", {}),
                        "support_traj_ids": best_candidate.get("support_traj_ids", []),
                        "reasoning": result.get("reasoning", ""),
                    }]

                for item in selected_items:
                    raw_target = item["coordinates"]

                    if hasattr(raw_target, 'tolist'):
                        target_n = raw_target.tolist()
                    else:
                        target_n = list(raw_target)
                    target_n = [float(x) for x in target_n]

                    # Preserve coordinate precision in the serialized action.
                    action_str = f"{base_n[0]:.12f},{base_n[1]:.12f},{target_n[0]:.12f},{target_n[1]:.12f}"

                    proposals.append({
                        "cluster_id": cluster_id,
                        "base_node": base_n,
                        "target_node": target_n,
                        "base_type": base_record.get("type", "unknown"),
                        "evidence": {
                            "flow": "rs_traj_flow",
                            "naive": "rs_traj_naive",
                            "none": "rs_only",
                        }.get(get_traj_usage_mode(), "rs_traj_flow"),
                        "visual_reasoning": item.get("reasoning", result["reasoning"]),
                        "candidate_origin": item.get("candidate_origin", "real"),
                        "virtual_link_info": item.get("virtual_link_info"),
                        "suggested_action_input": action_str
                    })

            else:
                skipped_count += 1

        # Store compact proposals and return a summary to the agent.
        compact_proposals = _compact_proposals_for_config(proposals)
        save_to_config("LATEST_ANALYSIS_LOG_RAW", compact_proposals)
        save_to_config("LATEST_ANALYSIS_LOG", compact_proposals)
        raw_history = load_from_config("CLUSTER_RAW_PROPOSALS", {})
        raw_history[cluster_id] = compact_proposals
        save_to_config("CLUSTER_RAW_PROPOSALS", raw_history)

        return json.dumps({
            "cluster_id": cluster_id,
            "total_nodes": len(nodes_in_cluster),
            "successful_proposals": len(proposals),
            "no_candidate_nodes": skipped_count,
            # Limit the size of the agent context.
            # "proposed_connections": proposals,
            "found_proposals": len(proposals),
            "preview": f"Generated {len(proposals)} proposals. See log for details.",
            "note": (
                "**SYSTEM NOTICE**:\n"
                    "1. Analysis data has been saved to the system log.\n" 
                    "2. You DO NOT have permission to execute connections directly.\n"
                    "3. Please output a Final Answer summarizing that analysis is complete."
            )
        }, ensure_ascii=False, indent=2)


class ConsolidateClusterProposals:
    def __init__(self, env):
        self.env = env
        self._latest_small_structure_actions = []
        self._latest_original_edge_deletions = []
        self._latest_intersection_split_added = 0
        self._latest_road_intersection_split_added = 0

    @prompts(
        name="Consolidate Cluster Proposals",
        description=(
                "Post-process the raw connection proposals inside one cluster. "
                "This tool removes invalid planar crossings, suppresses tiny abnormal local structures, "
                "and filters suspicious short bridges across parallel roads before Critic review. "
                "Input: Cluster ID such as '1'."
        )
    )
    def inference(self, cluster_id_str: str) -> str:
        cluster_id = str(cluster_id_str).strip()
        self._latest_small_structure_actions = []
        self._latest_original_edge_deletions = []
        self._latest_intersection_split_added = 0
        self._latest_road_intersection_split_added = 0
        raw_proposals = load_from_config("LATEST_ANALYSIS_LOG_RAW", [])
        cluster_proposals = [p for p in raw_proposals if str(p.get("cluster_id", cluster_id)) == cluster_id]

        if not cluster_proposals:
            save_to_config("LATEST_ANALYSIS_LOG", [])
            final_history = load_from_config("CLUSTER_FINAL_PROPOSALS", {})
            final_history[cluster_id] = []
            save_to_config("CLUSTER_FINAL_PROPOSALS", final_history)
            return json.dumps({
                "cluster_id": cluster_id,
                "raw_count": 0,
                "final_count": 0,
                "note": "No raw proposals found for this cluster."
            }, ensure_ascii=False, indent=2)

        filtered = self._resolve_crossing_conflicts(cluster_proposals)
        filtered = self._suppress_road_crossing_links(filtered)
        filtered = self._suppress_redundant_virtual_links(filtered)
        filtered = self._suppress_small_structures(filtered)
        filtered = self._suppress_parallel_bridge_links_unified(filtered)

        filtered_compact = _compact_proposals_for_config(filtered)
        save_to_config("LATEST_ANALYSIS_LOG", filtered_compact)
        final_history = load_from_config("CLUSTER_FINAL_PROPOSALS", {})
        final_history[cluster_id] = filtered_compact
        save_to_config("CLUSTER_FINAL_PROPOSALS", final_history)
        summary_history = load_from_config("CLUSTER_CONSOLIDATION_SUMMARY", {})
        summary_history[cluster_id] = {
            "cluster_id": cluster_id,
            "raw_count": len(cluster_proposals),
            "final_count": len(filtered),
            "removed_count": max(
                0,
                len(cluster_proposals)
                + self._latest_intersection_split_added
                + self._latest_road_intersection_split_added
                - len(filtered)
            ),
            "intersection_split_added_count": self._latest_intersection_split_added,
            "road_intersection_split_added_count": self._latest_road_intersection_split_added,
            "small_structure_actions": self._latest_small_structure_actions,
            "delete_original_edges": self._latest_original_edge_deletions,
        }
        save_to_config("CLUSTER_CONSOLIDATION_SUMMARY", summary_history)

        return json.dumps({
            "cluster_id": cluster_id,
            "raw_count": len(cluster_proposals),
            "final_count": len(filtered),
            "removed_count": max(
                0,
                len(cluster_proposals)
                + self._latest_intersection_split_added
                + self._latest_road_intersection_split_added
                - len(filtered)
            ),
            "intersection_split_added_count": self._latest_intersection_split_added,
            "road_intersection_split_added_count": self._latest_road_intersection_split_added,
            "small_structure_actions": self._latest_small_structure_actions,
            "delete_original_edges": self._latest_original_edge_deletions,
            "note": "Cluster proposals consolidated and saved to LATEST_ANALYSIS_LOG."
        }, ensure_ascii=False, indent=2)

    def _proposal_line(self, proposal):
        return LineString([tuple(proposal["base_node"]), tuple(proposal["target_node"])])

    def _normalize_action_key(self, action_text):
        text = str(action_text or "").strip()
        if not text:
            return None
        values = re.findall(r"[-+]?\d+(?:\.\d+)?", text)
        if len(values) >= 4:
            try:
                return ",".join(f"{float(value):.12f}" for value in values[:4])
            except ValueError:
                pass
        return " ".join(text.split())

    def _normalize_action_key_undirected(self, action_text):
        text = str(action_text or "").strip()
        if not text:
            return None
        values = re.findall(r"[-+]?\d+(?:\.\d+)?", text)
        if len(values) >= 4:
            try:
                p1 = (float(values[0]), float(values[1]))
                p2 = (float(values[2]), float(values[3]))
                left, right = sorted((p1, p2))
                return (
                    f"{left[0]:.12f},{left[1]:.12f},"
                    f"{right[0]:.12f},{right[1]:.12f}"
                )
            except ValueError:
                pass
        return " ".join(text.split())

    def _proposal_source_group(self, proposal):
        for link in proposal.get("source_links") or []:
            key = self._normalize_action_key_undirected(link.get("original_action"))
            if key:
                return key
        return self._normalize_action_key_undirected(proposal.get("suggested_action_input"))

    def _road_entry_is_independent_existing_support(self, entry):
        edge_type = str(entry.get("type", "") or "").strip().lower()
        edge_id = str(entry.get("id", "") or "").strip().lower()
        if edge_type in {"optimized", "candidate", "new_connection", "flow_virtual"}:
            return False
        if edge_id in {"new_connection", "flow_virtual"} or "new_connection" in edge_id:
            return False
        return True

    def _proposal_length_m(self, proposal):
        p1 = proposal["base_node"]
        p2 = proposal["target_node"]
        return haversine_distance(p1[0], p1[1], p2[0], p2[1])

    def _is_target_existing_node(self, proposal):
        road_graph = self.env.get_road_graph()
        return tuple(proposal["target_node"]) in road_graph.nodes()

    def _parse_reasoning_features(self, reasoning_text):
        text = reasoning_text or ""

        def extract_bool(name):
            match = re.search(rf"{name}\s*=\s*(TRUE|FALSE)", text, re.IGNORECASE)
            if match:
                return match.group(1).upper() == "TRUE"
            return None

        def extract_float(name):
            match = re.search(rf"{name}\s*=\s*([-+]?\d*\.?\d+)", text, re.IGNORECASE)
            if match:
                try:
                    return float(match.group(1))
                except ValueError:
                    return None
            return None

        smooth_bool = extract_bool("Smooth")
        if smooth_bool is None:
            angle_match = re.search(r"Smooth\s*=\s*(TRUE|FALSE)\s*([-+]?\d*\.?\d+)?", text, re.IGNORECASE)
            smooth_angle = float(angle_match.group(2)) if angle_match and angle_match.group(2) else None
        else:
            angle_match = re.search(r"Smooth\s*=\s*(TRUE|FALSE)\s*([-+]?\d*\.?\d+)?", text, re.IGNORECASE)
            smooth_angle = float(angle_match.group(2)) if angle_match and angle_match.group(2) else None

        return {
            "smooth": smooth_bool,
            "smooth_angle": smooth_angle,
            "gps": extract_bool("GPS"),
            "flow_ratio": extract_float("Flow_ratio"),
            "flow_deviation": extract_float("flow_deviation"),
            "toporisk": extract_bool("TopoRisk"),
            "obstacle": extract_bool("Obstacle")
        }

    def _proposal_priority(self, proposal):
        reasoning_features = self._parse_reasoning_features(proposal.get("visual_reasoning", ""))
        topo_risk = reasoning_features["toporisk"]
        obstacle = reasoning_features["obstacle"]
        gps = reasoning_features["gps"]
        smooth = reasoning_features["smooth"]
        flow_deviation = reasoning_features["flow_deviation"]
        flow_ratio = reasoning_features["flow_ratio"]
        smooth_angle = reasoning_features["smooth_angle"]

        return (
            1 if topo_risk is False else 0,
            1 if obstacle is False else 0,
            1 if gps is True else 0,
            1 if smooth is True else 0,
            -(flow_deviation if flow_deviation is not None else 999.0),
            flow_ratio if flow_ratio is not None else -1.0,
            1 if self._is_target_existing_node(proposal) else 0,
            -(smooth_angle if smooth_angle is not None else 999.0),
            -self._proposal_length_m(proposal)
        )

    def _proposal_flow_alignment_features(self, proposal):
        if not is_traj_flow_enabled():
            return {
                "has_flow": False,
                "rating": "Trajectory flow disabled",
                "flow_diff": 999.0,
                "flow_percent": 0.0,
                "flow_idx": -1
            }

        base_node = tuple(proposal["base_node"])
        target_node = tuple(proposal["target_node"])

        try:
            dominant_flows = self.env.get_dominant_flow_features(base_node)
            rating, flow_diff, flow_percent, flow_idx = self.env.get_candidate_flow_alignment(
                base_node, target_node, dominant_flows
            )
        except Exception:
            return {
                "has_flow": False,
                "rating": "No data",
                "flow_diff": 999.0,
                "flow_percent": 0.0,
                "flow_idx": -1
            }

        has_flow = not isinstance(dominant_flows, str) and bool(dominant_flows)
        return {
            "has_flow": has_flow,
            "rating": rating,
            "flow_diff": float(flow_diff),
            "flow_percent": float(flow_percent),
            "flow_idx": int(flow_idx)
        }

    def _proposal_cycle_removal_score(self, proposal):
        flow_info = self._proposal_flow_alignment_features(proposal)
        features = self._parse_reasoning_features(proposal.get("visual_reasoning", ""))
        length_m = self._proposal_length_m(proposal)

        score = 0.0
        score += max(0.0, 1.0 - float(flow_info["flow_percent"])) * 6.0
        score += min(4.0, max(0.0, float(flow_info["flow_diff"])) / 12.0)
        if features["toporisk"]:
            score += 2.5
        if features["obstacle"]:
            score += 2.0
        if not flow_info["has_flow"]:
            score += 1.5
        if str(proposal.get("candidate_origin", "")).lower() == "flow_virtual":
            score += 1.0
        score += max(0.0, 18.0 - float(length_m)) / 18.0
        if self._is_target_existing_node(proposal):
            score -= 0.75
        return float(score)

    def _edge_vector_from_endpoint(self, line, endpoint):
        coords = list(line.coords)
        if len(coords) < 2:
            return None
        if tuple(coords[0]) == tuple(endpoint):
            other = coords[1]
        elif tuple(coords[-1]) == tuple(endpoint):
            other = coords[-2]
        else:
            return None
        return np.array([float(other[0]) - float(endpoint[0]), float(other[1]) - float(endpoint[1])], dtype=float)

    def _incident_external_vectors(self, node, proposals, cycle_proposal_indices, boundary_roads):
        road_graph = self.env.get_road_graph()
        if road_graph is None:
            return []

        node = tuple(node)
        cycle_road_keys = {
            tuple(entry["edge_key"])
            for entry in boundary_roads
            if entry.get("edge_key") is not None
        }
        vectors = []

        if node in road_graph.nodes():
            for nbr in road_graph.neighbors(node):
                edge_key = tuple(sorted((node, nbr)))
                if edge_key in cycle_road_keys:
                    continue
                vectors.append(
                    np.array([float(nbr[0]) - float(node[0]), float(nbr[1]) - float(node[1])], dtype=float)
                )

        cycle_idx_set = set(cycle_proposal_indices)
        for idx, proposal in enumerate(proposals):
            if idx in cycle_idx_set:
                continue
            base = tuple(proposal["base_node"])
            target = tuple(proposal["target_node"])
            if base == node:
                vectors.append(np.array([float(target[0]) - float(node[0]), float(target[1]) - float(node[1])], dtype=float))
            elif target == node:
                vectors.append(np.array([float(base[0]) - float(node[0]), float(base[1]) - float(node[1])], dtype=float))
        return vectors

    def _incident_cycle_vectors(
            self,
            node,
            proposals,
            cycle_proposal_indices,
            boundary_roads,
            exclude_proposal_idx=None,
            exclude_road_key=None,
    ):
        node = tuple(node)
        vectors = []
        for idx in cycle_proposal_indices:
            if idx == exclude_proposal_idx:
                continue
            proposal = proposals[idx]
            line = self._proposal_line(proposal)
            vec = self._edge_vector_from_endpoint(line, node)
            if vec is not None:
                vectors.append(vec)
        for entry in boundary_roads:
            if exclude_road_key is not None and tuple(entry.get("edge_key")) == tuple(exclude_road_key):
                continue
            line = entry.get("line")
            if line is None:
                continue
            vec = self._edge_vector_from_endpoint(line, node)
            if vec is not None:
                vectors.append(vec)
        return vectors

    def _best_external_alignment_angle(self, edge_vec, external_vectors):
        if edge_vec is None or not external_vectors:
            return None
        return min(self._vector_angle_diff(edge_vec, ext_vec) for ext_vec in external_vectors)

    def _line_orientation_deg(self, line):
        coords = list(line.coords)
        if len(coords) < 2:
            return None
        dx = float(coords[-1][0]) - float(coords[0][0])
        dy = float(coords[-1][1]) - float(coords[0][1])
        if abs(dx) < 1e-12 and abs(dy) < 1e-12:
            return None
        angle = float(np.degrees(np.arctan2(dy, dx)))
        if angle < 0.0:
            angle += 180.0
        if angle >= 180.0:
            angle -= 180.0
        return angle

    def _undirected_angle_gap_deg(self, angle_a, angle_b):
        if angle_a is None or angle_b is None:
            return 180.0
        diff = abs(float(angle_a) - float(angle_b))
        if diff > 90.0:
            diff = 180.0 - diff
        return float(diff)

    def _cycle_major_direction_groups(self, proposals, cycle_proposal_indices, boundary_roads, angle_thresh_deg=20.0):
        edge_items = []
        for idx in cycle_proposal_indices:
            proposal = proposals[idx]
            line = self._proposal_line(proposal)
            angle = self._line_orientation_deg(line)
            if angle is None:
                continue
            edge_items.append({
                "source": "proposal",
                "line": line,
                "weight": float(max(1.0, self._proposal_length_m(proposal))),
                "angle": angle,
            })

        for entry in boundary_roads:
            line = entry.get("line")
            if line is None:
                continue
            angle = self._line_orientation_deg(line)
            if angle is None:
                continue
            edge_items.append({
                "source": "road",
                "line": line,
                "weight": float(max(1.0, self._line_length_m(line))),
                "angle": angle,
            })

        edge_items.sort(key=lambda item: item["weight"], reverse=True)
        groups = []
        for item in edge_items:
            assigned = False
            for group in groups:
                if self._undirected_angle_gap_deg(item["angle"], group["angle"]) <= float(angle_thresh_deg):
                    total_weight = group["weight"] + item["weight"]
                    group["angle"] = ((group["angle"] * group["weight"]) + (item["angle"] * item["weight"])) / total_weight
                    group["weight"] = total_weight
                    group["count"] += 1
                    assigned = True
                    break
            if not assigned:
                groups.append({
                    "angle": float(item["angle"]),
                    "weight": float(item["weight"]),
                    "count": 1,
                })

        groups.sort(key=lambda item: (item["weight"], item["count"]), reverse=True)
        return groups[:2]

    def _edge_major_group_alignment_score(self, line, major_groups):
        if not major_groups:
            return 0.0
        angle = self._line_orientation_deg(line)
        if angle is None:
            return 0.0
        best_gap = min(self._undirected_angle_gap_deg(angle, group["angle"]) for group in major_groups)
        if best_gap <= 12.0:
            return -1.5
        if best_gap <= 22.0:
            return -0.5
        if best_gap >= 40.0:
            return 2.0
        return 1.0

    def _edge_cycle_role_score(
            self,
            line,
            endpoints,
            proposals,
            cycle_proposal_indices,
            boundary_roads,
            major_groups=None,
            exclude_proposal_idx=None,
            exclude_road_key=None,
    ):
        role_score = 0.0
        improved_endpoints = 0
        exclude_road_key = tuple(exclude_road_key) if exclude_road_key is not None else None

        role_score += self._edge_major_group_alignment_score(line, major_groups)

        for node in endpoints:
            candidate_vec = self._edge_vector_from_endpoint(line, node)
            external_vectors = self._incident_external_vectors(
                node=node,
                proposals=proposals,
                cycle_proposal_indices=cycle_proposal_indices,
                boundary_roads=boundary_roads,
            )
            alt_cycle_vectors = self._incident_cycle_vectors(
                node=node,
                proposals=proposals,
                cycle_proposal_indices=cycle_proposal_indices,
                boundary_roads=boundary_roads,
                exclude_proposal_idx=exclude_proposal_idx,
                exclude_road_key=exclude_road_key,
            )

            candidate_angle = self._best_external_alignment_angle(candidate_vec, external_vectors)
            alt_angle = None
            if external_vectors and alt_cycle_vectors:
                alt_angle = min(
                    self._best_external_alignment_angle(alt_vec, external_vectors)
                    for alt_vec in alt_cycle_vectors
                )

            if candidate_angle is None and alt_angle is not None:
                role_score += 2.0
                improved_endpoints += 1
                continue

            if candidate_angle is None:
                continue

            if candidate_angle <= 18.0:
                role_score -= 1.0

            if alt_angle is None:
                continue

            improvement = float(candidate_angle) - float(alt_angle)
            if improvement > 8.0:
                role_score += min(3.0, improvement / 12.0)
                improved_endpoints += 1
            elif improvement < -8.0:
                role_score -= min(2.0, abs(improvement) / 16.0)

        if improved_endpoints >= 2:
            role_score += 1.5
        return float(role_score)

    def _proposal_cycle_role_score(self, proposal_idx, proposals, cycle_proposal_indices, boundary_roads):
        proposal = proposals[proposal_idx]
        line = self._proposal_line(proposal)
        endpoints = [tuple(proposal["base_node"]), tuple(proposal["target_node"])]
        return self._edge_cycle_role_score(
            line=line,
            endpoints=endpoints,
            proposals=proposals,
            cycle_proposal_indices=cycle_proposal_indices,
            boundary_roads=boundary_roads,
            major_groups=self._cycle_major_direction_groups(proposals, cycle_proposal_indices, boundary_roads),
            exclude_proposal_idx=proposal_idx,
        )

    def _road_cycle_role_score(self, entry, proposals, cycle_proposal_indices, boundary_roads):
        line = entry.get("line")
        if line is None:
            return 0.0
        endpoints = [tuple(entry.get("u")), tuple(entry.get("v"))]
        return self._edge_cycle_role_score(
            line=line,
            endpoints=endpoints,
            proposals=proposals,
            cycle_proposal_indices=cycle_proposal_indices,
            boundary_roads=boundary_roads,
            major_groups=self._cycle_major_direction_groups(proposals, cycle_proposal_indices, boundary_roads),
            exclude_road_key=entry.get("edge_key"),
        )

    def _resolve_cycle_by_anchor_paths(self, proposals, cycle_proposal_indices, boundary_roads):
        edge_infos = []
        proposal_by_key = defaultdict(list)
        road_by_key = defaultdict(list)

        for idx in cycle_proposal_indices:
            proposal = proposals[idx]
            line = self._proposal_line(proposal)
            if line is None or line.is_empty:
                continue
            u = tuple(proposal["base_node"])
            v = tuple(proposal["target_node"])
            key = canonical_edge_key(u, v)
            proposal_by_key[key].append(idx)
            edge_infos.append({
                "source": "proposal",
                "proposal_idx": idx,
                "u": u,
                "v": v,
                "edge_key": key,
                "length_m": self._proposal_length_m(proposal),
            })

        for entry in boundary_roads:
            line = entry.get("line")
            if line is None or line.is_empty:
                continue
            u = tuple(entry.get("u"))
            v = tuple(entry.get("v"))
            key = canonical_edge_key(u, v)
            road_by_key[key].append(entry)
            edge_infos.append({
                "source": "road",
                "entry": entry,
                "u": u,
                "v": v,
                "edge_key": key,
                "length_m": self._line_length_m(line),
            })

        if len(edge_infos) < 3:
            return None

        boundary_graph = nx.Graph()
        for edge in edge_infos:
            boundary_graph.add_edge(tuple(edge["u"]), tuple(edge["v"]))
        cycles = [cycle for cycle in nx.cycle_basis(boundary_graph) if len(cycle) >= 3]
        if not cycles:
            return None
        cycles.sort(key=len)

        road_graph = self.env.get_road_graph()
        cycle_idx_set = set(cycle_proposal_indices)

        def _outside_neighbors(node, cycle_set):
            node = tuple(node)
            neighbors = []
            if road_graph is not None and node in road_graph.nodes():
                for nb in road_graph.neighbors(node):
                    if tuple(nb) not in cycle_set:
                        neighbors.append(tuple(nb))
            for idx, proposal in enumerate(proposals):
                if idx in cycle_idx_set:
                    continue
                base = tuple(proposal["base_node"])
                target = tuple(proposal["target_node"])
                if base == node and target not in cycle_set:
                    neighbors.append(target)
                elif target == node and base not in cycle_set:
                    neighbors.append(base)
            return neighbors

        best_resolution = None
        for cycle_nodes in cycles:
            resolution = select_cycle_anchor_paths(
                cycle_nodes=cycle_nodes,
                edge_infos=edge_infos,
                external_neighbors_fn=_outside_neighbors,
            )
            if resolution.get("strategy") == "multi_anchor_keep_all_supported":
                return resolution
            drop_keys = set(resolution.get("drop_edge_keys", set()))
            if not drop_keys:
                continue
            drop_proposal_indices = set()
            drop_roads = []
            for key in drop_keys:
                drop_proposal_indices.update(proposal_by_key.get(key, []))
                drop_roads.extend(road_by_key.get(key, []))
            resolution["drop_road_entries"] = drop_roads
            if drop_proposal_indices:
                resolution["drop_proposal_indices"] = sorted(drop_proposal_indices)
                return resolution
            if best_resolution is None:
                best_resolution = resolution
        return best_resolution

    def _serialize_road_entry_for_deletion(self, entry):
        line = entry.get("line")
        coords = [list(pt) for pt in line.coords] if line is not None else []
        return {
            "fid": entry.get("fid"),
            "edge_key": [list(pt) for pt in entry.get("edge_key", [])] if entry.get("edge_key") else None,
            "u": list(entry.get("u")) if entry.get("u") is not None else None,
            "v": list(entry.get("v")) if entry.get("v") is not None else None,
            "type": entry.get("type"),
            "id": entry.get("id"),
            "length_m": float(round(self._line_length_m(line), 3)) if line is not None else None,
            "coords": coords,
        }

    def _edge_deletion_preserves_local_connectivity(
            self,
            proposals,
            proposal_indices,
            boundary_roads,
            drop_proposal_indices,
            drop_road_entries,
            allowed_separate_nodes=None,
    ):
        road_graph = self.env.get_road_graph()
        if road_graph is None:
            return False

        drop_proposal_indices = set(drop_proposal_indices or [])
        drop_road_keys = {
            tuple(entry.get("edge_key"))
            for entry in (drop_road_entries or [])
            if entry.get("edge_key") is not None
        }

        affected_nodes = set()
        for idx in drop_proposal_indices:
            line = self._proposal_line(proposals[idx])
            coords = [tuple(pt) for pt in line.coords]
            affected_nodes.update(coords)
        for entry in drop_road_entries or []:
            line = entry.get("line")
            if line is not None:
                affected_nodes.update(tuple(pt) for pt in line.coords)

        graph = self._build_cluster_noded_graph(
            proposals=proposals,
            road_entries=self._get_local_road_entries(proposals),
            drop_proposal_indices=drop_proposal_indices,
            drop_road_edge_keys=drop_road_keys,
        )

        allowed_separate_nodes = {tuple(node) for node in (allowed_separate_nodes or [])}
        for node in allowed_separate_nodes:
            if node not in graph.nodes() or graph.degree(node) <= 0:
                return False

        check_nodes = [
            node for node in affected_nodes
            if node in graph.nodes() and node not in allowed_separate_nodes
        ]
        if len(check_nodes) <= 1:
            return False
        first = check_nodes[0]
        return all(nx.has_path(graph, first, node) for node in check_nodes[1:])

    def _build_cluster_noded_graph(
            self,
            proposals,
            road_entries=None,
            drop_proposal_indices=None,
            drop_road_edge_keys=None,
            min_len_m=0.05,
    ):
        road_graph = self.env.get_road_graph()
        graph = nx.Graph()
        drop_proposal_indices = set(drop_proposal_indices or [])
        drop_road_edge_keys = {
            tuple(edge_key)
            for edge_key in (drop_road_edge_keys or [])
            if edge_key is not None
        }

        if road_graph is not None:
            for u, v in road_graph.edges():
                edge_key = canonical_edge_key(tuple(u), tuple(v))
                if edge_key in drop_road_edge_keys:
                    continue
                graph.add_edge(tuple(u), tuple(v))

        local_entries = list(road_entries) if road_entries is not None else self._get_local_road_entries(proposals)
        local_lines = []
        for entry in local_entries:
            edge_key = tuple(entry.get("edge_key")) if entry.get("edge_key") is not None else None
            if edge_key in drop_road_edge_keys:
                continue
            line = entry.get("line")
            if line is None or line.is_empty:
                continue
            local_lines.append(line)

        for idx, proposal in enumerate(proposals):
            if idx in drop_proposal_indices:
                continue
            line = self._proposal_line(proposal)
            if line is None or line.is_empty:
                continue
            coords = [tuple(pt) for pt in line.coords]
            if len(coords) >= 2:
                graph.add_edge(coords[0], coords[-1])
            local_lines.append(line)

        if not local_lines:
            return graph

        try:
            merged = unary_union(local_lines)
        except Exception:
            return graph

        def _iter_lines(geom):
            if geom is None or geom.is_empty:
                return
            if geom.geom_type == "LineString":
                yield geom
            elif geom.geom_type == "MultiLineString":
                for item in geom.geoms:
                    yield from _iter_lines(item)
            elif geom.geom_type == "GeometryCollection":
                for item in geom.geoms:
                    yield from _iter_lines(item)

        for line in _iter_lines(merged):
            coords = [tuple(pt) for pt in line.coords]
            for start, end in zip(coords[:-1], coords[1:]):
                if start == end:
                    continue
                if self._node_distance_m(start, end) < float(min_len_m):
                    continue
                graph.add_edge(start, end)
        return graph

    def _expanded_bbox(self, proposals, padding=0.00025):
        xs = []
        ys = []
        for p in proposals:
            xs.extend([p["base_node"][0], p["target_node"][0]])
            ys.extend([p["base_node"][1], p["target_node"][1]])
        return min(xs) - padding, min(ys) - padding, max(xs) + padding, max(ys) + padding

    def _get_local_road_lines(self, proposals):
        return [entry["line"] for entry in self._get_local_road_entries(proposals)]

    def _get_local_road_entries(self, proposals):
        road_graph = self.env.get_road_graph()
        if road_graph is None:
            return []
        bbox = self._expanded_bbox(proposals)
        local_entries = []
        seen = set()

        for u, v, data in road_graph.edges(data=True):
            edge_key = tuple(sorted((u, v)))
            if edge_key in seen:
                continue
            seen.add(edge_key)
            edge_line = self._edge_line_from_data(u, v, data)
            if edge_line is None or edge_line.is_empty:
                continue
            minx, miny, maxx, maxy = edge_line.bounds
            if maxx < bbox[0] or maxy < bbox[1] or minx > bbox[2] or miny > bbox[3]:
                continue
            local_entries.append({
                "edge_key": edge_key,
                "fid": data.get("fid"),
                "type": data.get("type"),
                "id": data.get("id"),
                "u": u,
                "v": v,
                "line": edge_line,
            })
        return local_entries

    def _polygon_area_m2(self, polygon):
        coords = list(polygon.exterior.coords)
        if len(coords) < 4:
            return 0.0
        ref_lat = polygon.centroid.y
        meter_coords = []
        for x, y in coords:
            dx = x * 111320.0 * np.cos(np.radians(ref_lat))
            dy = y * 111320.0
            meter_coords.append((dx, dy))
        area = 0.0
        for idx in range(len(meter_coords) - 1):
            x1, y1 = meter_coords[idx]
            x2, y2 = meter_coords[idx + 1]
            area += x1 * y2 - x2 * y1
        return abs(area) * 0.5

    def _line_contributes_to_boundary(self, boundary, line, min_overlap=1e-6):
        inter = boundary.intersection(line)
        if inter.is_empty:
            return False
        return getattr(inter, "length", 0.0) > min_overlap

    def _road_entry_contributes_to_boundary(self, boundary, entry, min_overlap=1e-6):
        line = entry.get("line")
        if line is None:
            return False
        return self._line_contributes_to_boundary(boundary, line, min_overlap=min_overlap)

    def _replaceable_boundary_road_candidates(
            self,
            boundary_roads,
            proposal_lines,
            proposals=None,
            cycle_proposal_indices=None,
            max_replace_edge_len_m=12.0,
            min_len_ratio_to_other_roads=0.35,
    ):
        candidates = []
        for entry in boundary_roads:
            line = entry["line"]
            length_m = self._line_length_m(line)
            if length_m > float(max_replace_edge_len_m):
                continue

            other_road_lengths = [
                self._line_length_m(other["line"])
                for other in boundary_roads
                if other is not entry
            ]
            max_other_len = max(other_road_lengths) if other_road_lengths else 0.0
            if max_other_len > 0 and length_m > max_other_len * float(min_len_ratio_to_other_roads):
                continue

            replace_score = self._replace_original_edge_score(
                entry=entry,
                proposal_lines=proposal_lines,
                boundary_roads=boundary_roads,
                length_m=length_m,
            )
            role_score = 0.0
            if proposals is not None and cycle_proposal_indices is not None:
                role_score = self._road_cycle_role_score(
                    entry=entry,
                    proposals=proposals,
                    cycle_proposal_indices=cycle_proposal_indices,
                    boundary_roads=boundary_roads,
                )
            candidates.append({
                "fid": entry.get("fid"),
                "edge_key": entry.get("edge_key"),
                "u": list(entry.get("u")) if entry.get("u") is not None else None,
                "v": list(entry.get("v")) if entry.get("v") is not None else None,
                "length_m": float(round(length_m, 3)),
                "replace_score": float(round(replace_score, 3)),
                "role_score": float(round(role_score, 3)),
                "total_score": float(round(replace_score + role_score, 3)),
                "coords": [list(pt) for pt in line.coords],
            })
        candidates.sort(key=lambda item: (-item["total_score"], item["length_m"]))
        return candidates

    def _replace_original_edge_score(self, entry, proposal_lines, boundary_roads, length_m):
        score = 0.0
        score += max(0.0, 12.0 - float(length_m))

        line = entry["line"]
        incident_proposal = False
        for proposal_line in proposal_lines:
            for coord in line.coords:
                if self._point_line_distance_m(coord, proposal_line) <= 3.0:
                    incident_proposal = True
                    break
            if incident_proposal:
                break
        if incident_proposal:
            score += 4.0

        other_lengths = [self._line_length_m(other["line"]) for other in boundary_roads if other is not entry]
        if other_lengths and float(length_m) < max(other_lengths) * 0.25:
            score += 3.0

        return score

    def _resolve_crossing_conflicts(self, proposals):
        if len(proposals) < 2:
            return proposals

        split_points_by_idx = defaultdict(list)
        for i in range(len(proposals) - 1):
            line_i = self._proposal_line(proposals[i])
            if line_i.is_empty:
                continue
            for j in range(i + 1, len(proposals)):
                line_j = self._proposal_line(proposals[j])
                if line_j.is_empty or not line_i.crosses(line_j):
                    continue
                inter = line_i.intersection(line_j)
                for pt in self._intersection_points(inter):
                    if not self._point_is_strictly_inside_line(pt, line_i):
                        continue
                    if not self._point_is_strictly_inside_line(pt, line_j):
                        continue
                    split_points_by_idx[i].append(pt)
                    split_points_by_idx[j].append(pt)

        if not split_points_by_idx:
            return proposals

        out = []
        split_originals = 0
        split_segments = 0
        for idx, proposal in enumerate(proposals):
            split_points = split_points_by_idx.get(idx, [])
            if not split_points:
                out.append(proposal)
                continue

            line = self._proposal_line(proposal)
            ordered_points = self._ordered_unique_line_points(line, split_points)
            if len(ordered_points) < 2:
                out.append(proposal)
                continue

            segments = []
            for seg_idx in range(len(ordered_points) - 1):
                start = ordered_points[seg_idx]
                end = ordered_points[seg_idx + 1]
                if self._line_segment_length_m(start, end) < 0.05:
                    continue
                segments.append(self._make_split_proposal_segment(proposal, start, end, seg_idx, len(ordered_points) - 1))

            if len(segments) <= 1:
                out.append(proposal)
                continue
            out.extend(segments)
            split_originals += 1
            split_segments += len(segments)

        self._latest_intersection_split_added = max(0, split_segments - split_originals)
        if split_originals:
            print(
                "      [Cluster Intersection Split] "
                f"Split {split_originals} crossing proposal(s) into {split_segments} segment(s); "
                "no proposal was removed by crossing conflict."
            )
        return out

    def _point_is_strictly_inside_line(self, point, line, endpoint_tol_m=0.2):
        if point is None or point.is_empty or line is None or line.is_empty:
            return False
        ref_lat = float(line.centroid.y)
        line_xy = LineString(self._to_local_xy(list(line.coords), ref_lat=ref_lat))
        point_xy = Point(self._to_local_xy([(point.x, point.y)], ref_lat=ref_lat)[0])
        pos = float(line_xy.project(point_xy))
        length = float(line_xy.length)
        return endpoint_tol_m < pos < max(endpoint_tol_m, length - endpoint_tol_m)

    def _ordered_unique_line_points(self, line, split_points, duplicate_tol_m=0.05):
        ref_lat = float(line.centroid.y)
        line_xy = LineString(self._to_local_xy(list(line.coords), ref_lat=ref_lat))

        entries = []
        for coord in [line.coords[0], line.coords[-1]]:
            pt = Point(coord)
            pt_xy = Point(self._to_local_xy([(pt.x, pt.y)], ref_lat=ref_lat)[0])
            entries.append((float(line_xy.project(pt_xy)), pt))

        for pt in split_points:
            pt_xy = Point(self._to_local_xy([(pt.x, pt.y)], ref_lat=ref_lat)[0])
            entries.append((float(line_xy.project(pt_xy)), pt))

        entries.sort(key=lambda item: item[0])
        unique = []
        last_pos = None
        for pos, pt in entries:
            if last_pos is not None and abs(pos - last_pos) <= float(duplicate_tol_m):
                continue
            unique.append(pt)
            last_pos = pos
        return unique

    def _line_segment_length_m(self, start, end):
        return haversine_distance(float(start.x), float(start.y), float(end.x), float(end.y))

    def _make_split_proposal_segment(
            self,
            proposal,
            start,
            end,
            segment_idx,
            segment_count,
            split_type="split_from_crossing_proposal",
    ):
        start_coord = [round(float(start.x), 12), round(float(start.y), 12)]
        end_coord = [round(float(end.x), 12), round(float(end.y), 12)]
        split_proposal = dict(proposal)
        split_proposal["base_node"] = start_coord
        split_proposal["target_node"] = end_coord
        split_proposal["proposal_type"] = "intersection_split"
        split_proposal["suggested_action_input"] = (
            f"{start_coord[0]:.12f},{start_coord[1]:.12f},"
            f"{end_coord[0]:.12f},{end_coord[1]:.12f}"
        )

        source_links = list(proposal.get("source_links") or [])
        source_links.append({
            "type": split_type,
            "original_action": proposal.get("suggested_action_input"),
            "segment_index": int(segment_idx),
            "segment_count": int(segment_count),
        })
        split_proposal["source_links"] = source_links
        return split_proposal

    def _suppress_road_crossing_links(self, proposals):
        road_graph = self.env.get_road_graph()
        if road_graph is None or not proposals:
            return proposals

        split_points_by_idx = defaultdict(list)
        road_entries = self._get_local_road_entries(proposals)
        for proposal_idx, proposal in enumerate(proposals):
            proposal_line = self._proposal_line(proposal)
            for entry in road_entries:
                road_line = entry["line"]
                if not proposal_line.crosses(road_line):
                    continue
                if self._crossing_is_near_proposal_endpoint(proposal_line, road_line):
                    continue
                inter = proposal_line.intersection(road_line)
                for pt in self._intersection_points(inter):
                    if not self._point_is_strictly_inside_line(pt, proposal_line):
                        continue
                    if not self._point_is_strictly_inside_line(pt, road_line):
                        continue
                    split_points_by_idx[proposal_idx].append(pt)

        if not split_points_by_idx:
            return proposals

        out = []
        split_originals = 0
        split_segments = 0
        for idx, proposal in enumerate(proposals):
            split_points = split_points_by_idx.get(idx, [])
            if not split_points:
                out.append(proposal)
                continue

            line = self._proposal_line(proposal)
            ordered_points = self._ordered_unique_line_points(line, split_points)
            if len(ordered_points) < 2:
                out.append(proposal)
                continue

            segments = []
            for seg_idx in range(len(ordered_points) - 1):
                start = ordered_points[seg_idx]
                end = ordered_points[seg_idx + 1]
                if self._line_segment_length_m(start, end) < 0.05:
                    continue
                segments.append(
                    self._make_split_proposal_segment(
                        proposal,
                        start,
                        end,
                        seg_idx,
                        len(ordered_points) - 1,
                        split_type="split_from_road_crossing",
                    )
                )

            if len(segments) <= 1:
                out.append(proposal)
                continue
            out.extend(segments)
            split_originals += 1
            split_segments += len(segments)

        self._latest_road_intersection_split_added = max(0, split_segments - split_originals)
        if split_originals:
            print(
                "      [Cluster Road Intersection Split] "
                f"Split {split_originals} proposal(s) into {split_segments} segment(s) at existing-road crossings."
            )
        return out

    def _crossing_is_near_proposal_endpoint(self, proposal_line, road_line, endpoint_tol_m=3.0):
        inter = proposal_line.intersection(road_line)
        if inter.is_empty:
            return False

        endpoints = [Point(proposal_line.coords[0]), Point(proposal_line.coords[-1])]
        points = self._intersection_points(inter)
        if not points:
            return False

        ref_lat = float(proposal_line.centroid.y)
        for pt in points:
            pt_xy = Point(self._to_local_xy([(pt.x, pt.y)], ref_lat=ref_lat)[0])
            for endpoint in endpoints:
                endpoint_xy = Point(self._to_local_xy([(endpoint.x, endpoint.y)], ref_lat=ref_lat)[0])
                if pt_xy.distance(endpoint_xy) <= float(endpoint_tol_m):
                    return True
        return False

    def _intersection_points(self, geom):
        if geom.is_empty:
            return []
        if geom.geom_type == "Point":
            return [geom]
        if geom.geom_type == "MultiPoint":
            return list(geom.geoms)
        if geom.geom_type == "GeometryCollection":
            pts = []
            for sub in geom.geoms:
                pts.extend(self._intersection_points(sub))
            return pts
        if hasattr(geom, "coords"):
            coords = list(geom.coords)
            if not coords:
                return []
            return [Point(coords[0]), Point(coords[-1])]
        return []

    def _suppress_redundant_virtual_links(
            self,
            proposals,
            parallel_axis_deg=12.0,
            max_lateral_gap_m=8.0,
            min_axis_overlap_ratio=0.55,
            cluster_support_width_m=6.0,
            cluster_min_covered_ratio=0.8,
            sample_step_m=1.5,
    ):
        virtual_indices = [
            idx for idx, proposal in enumerate(proposals)
            if str(proposal.get("candidate_origin", "")).lower() == "flow_virtual"
        ]
        if not virtual_indices:
            return proposals

        remove_indices = set()
        if len(virtual_indices) >= 2:
            for left_pos in range(len(virtual_indices) - 1):
                i = virtual_indices[left_pos]
                if i in remove_indices:
                    continue
                line_i = self._proposal_line(proposals[i])
                for j in virtual_indices[left_pos + 1:]:
                    if j in remove_indices:
                        continue
                    line_j = self._proposal_line(proposals[j])
                    if not self._are_virtual_links_redundant(
                            line_i,
                            line_j,
                            parallel_axis_deg=parallel_axis_deg,
                            max_lateral_gap_m=max_lateral_gap_m,
                            min_axis_overlap_ratio=min_axis_overlap_ratio,
                    ):
                        continue
                    loser = j
                    if self._proposal_priority(proposals[j]) > self._proposal_priority(proposals[i]):
                        loser = i
                    remove_indices.add(loser)
                    if loser == i:
                        break

        redundant_road_entries = []
        redundant_road_keys = set()
        road_graph = self.env.get_road_graph()
        local_road_entries = self._get_local_road_entries(proposals)
        independent_road_entries = [
            entry for entry in local_road_entries
            if self._road_entry_is_independent_existing_support(entry)
        ]
        for idx in virtual_indices:
            if idx in remove_indices:
                continue
            proposal = proposals[idx]
            line = self._proposal_line(proposal)
            source_group = self._proposal_source_group(proposal)
            corridor_entries = self._parallel_corridor_support_entries(
                proposals,
                independent_road_entries,
                exclude_proposal_idx=idx,
                exclude_source_group=source_group,
            )
            dominated, domination = self._virtual_link_dominated_by_existing_corridor(
                line,
                corridor_entries,
                parallel_axis_deg=parallel_axis_deg,
                max_lateral_gap_m=max_lateral_gap_m,
                min_axis_overlap_ratio=min_axis_overlap_ratio,
                covered_width_m=cluster_support_width_m,
                min_covered_ratio=cluster_min_covered_ratio,
                sample_step_m=sample_step_m,
            )
            if dominated:
                proposal["cluster_virtual_redundancy_reason"] = (
                    "covered_by_longer_existing_candidate_road_corridor"
                    f"(coverage={domination['coverage']:.3f}, "
                    f"corridor_len={domination['corridor_length_m']:.1f}m, "
                    f"virtual_len={domination['virtual_length_m']:.1f}m)"
                )
                remove_indices.add(idx)
                continue
            graph_corridor = self._graph_connected_existing_corridor_dominating_virtual(
                virtual_line=line,
                road_entries=independent_road_entries,
                parallel_axis_deg=parallel_axis_deg,
                max_lateral_gap_m=max_lateral_gap_m,
                min_axis_overlap_ratio=min_axis_overlap_ratio,
                covered_width_m=cluster_support_width_m,
                min_covered_ratio=cluster_min_covered_ratio,
                sample_step_m=sample_step_m,
            )
            if graph_corridor is not None:
                proposal["cluster_virtual_redundancy_reason"] = (
                    "covered_by_graph_connected_existing_road_corridor"
                    f"(coverage={graph_corridor['coverage']:.3f}, "
                    f"corridor_len={graph_corridor['corridor_length_m']:.1f}m, "
                    f"virtual_len={graph_corridor['virtual_length_m']:.1f}m, "
                    f"edge_count={graph_corridor['edge_count']})"
                )
                remove_indices.add(idx)
                continue
            road_matches = self._parallel_redundant_roads_for_virtual_link(
                virtual_line=line,
                road_entries=independent_road_entries,
                parallel_axis_deg=parallel_axis_deg,
                max_lateral_gap_m=max_lateral_gap_m,
                min_axis_overlap_ratio=min_axis_overlap_ratio,
                covered_width_m=cluster_support_width_m,
                min_covered_ratio=cluster_min_covered_ratio,
                sample_step_m=sample_step_m,
            )
            for item in road_matches:
                entry = item["entry"]
                edge_key = tuple(entry.get("edge_key")) if entry.get("edge_key") is not None else None
                if edge_key is None or edge_key in redundant_road_keys:
                    continue
                protected_corridor = self._graph_connected_corridor_for_road_entry(
                    seed_entry=entry,
                    road_entries=independent_road_entries,
                    ref_line=line,
                    parallel_axis_deg=parallel_axis_deg,
                    max_lateral_gap_m=max_lateral_gap_m,
                    min_axis_overlap_ratio=min_axis_overlap_ratio,
                    min_corridor_length_m=max(
                        self._line_length_m(line) * 0.85,
                        self._line_length_m(entry.get("line")) + 6.0,
                    ),
                )
                if protected_corridor is not None:
                    proposal.setdefault("cluster_virtual_redundancy_skipped_roads", []).append({
                        "reason": "road_edge_belongs_to_graph_connected_existing_corridor",
                        "edge_key": [list(pt) for pt in edge_key],
                        "corridor_length_m": float(round(protected_corridor["length_m"], 3)),
                        "corridor_edge_count": int(len(protected_corridor["entries"])),
                    })
                    continue
                if road_graph is not None and not self._road_removal_preserves_endpoint_corridor_attachment(
                        entry,
                        proposals,
                        road_graph,
                        excluded_road_edge_keys=redundant_road_keys | {edge_key},
                ):
                    continue
                redundant_road_entries.append({
                    "entry": entry,
                    "virtual_idx": idx,
                    "coverage": item["coverage"],
                    "angle_gap": item["angle_gap"],
                    "lateral_gap_m": item["lateral_gap_m"],
                    "overlap_ratio": item["overlap_ratio"],
                })
                redundant_road_keys.add(edge_key)

        if redundant_road_entries:
            removed_original_edges = []
            for item in redundant_road_entries:
                record = self._serialize_road_entry_for_deletion(item["entry"])
                record["delete_reason"] = "parallel_redundant_with_flow_virtual"
                record["virtual_proposal_idx"] = int(item["virtual_idx"])
                record["coverage"] = float(round(item["coverage"], 3))
                record["angle_gap_deg"] = float(round(item["angle_gap"], 3))
                record["lateral_gap_m"] = float(round(item["lateral_gap_m"], 3))
                record["axis_overlap_ratio"] = float(round(item["overlap_ratio"], 3))
                removed_original_edges.append(record)
            self._latest_original_edge_deletions.extend(removed_original_edges)
            self._latest_small_structure_actions.append({
                "resolution": "delete_parallel_redundant_original_roads_overlapped_by_flow_virtual",
                "removed_original_edges": removed_original_edges,
            })
            print(
                "      [Cluster Virtual-Road Redundancy Guard] "
                f"Marked {len(removed_original_edges)} original road edge(s) for deletion "
                "near/overlapped by flow-virtual proposal(s)."
            )

        if not remove_indices:
            return proposals

        print(
            f"      [Cluster Virtual-Redundancy Guard] Removed {len(remove_indices)} "
            f"near-parallel redundant flow-virtual proposal(s)."
        )
        for idx in sorted(remove_indices):
            reason = proposals[idx].get("cluster_virtual_redundancy_reason")
            if reason:
                _log.debug(f"        -> dropped virtual proposal {idx}: {reason}")
        return [p for idx, p in enumerate(proposals) if idx not in remove_indices]

    def _parallel_redundant_roads_for_virtual_link(
            self,
            virtual_line,
            road_entries,
            parallel_axis_deg=12.0,
            max_lateral_gap_m=8.0,
            min_axis_overlap_ratio=0.55,
            covered_width_m=6.0,
            min_covered_ratio=0.8,
            sample_step_m=1.5,
            min_road_len_m=5.0,
            max_road_len_m=35.0,
            max_road_to_virtual_len_ratio=0.85,
            min_effective_gap_m=0.0,
    ):
        if virtual_line is None or virtual_line.is_empty:
            return []
        virtual_len_m = self._line_length_m(virtual_line)
        if virtual_len_m <= 1e-6:
            return []

        matches = []
        for entry in road_entries:
            road_line = entry.get("line")
            if road_line is None or road_line.is_empty:
                continue
            road_len_m = self._line_length_m(road_line)
            if road_len_m < float(min_road_len_m) or road_len_m > float(max_road_len_m):
                continue
            if road_len_m > virtual_len_m * float(max_road_to_virtual_len_ratio):
                continue

            angle_gap = self._line_angle_difference(virtual_line, road_line)
            if angle_gap > float(parallel_axis_deg):
                continue
            lateral_gap = self._line_lateral_gap_m(virtual_line, road_line)
            if lateral_gap < float(min_effective_gap_m) or lateral_gap > float(max_lateral_gap_m):
                continue
            overlap_ratio, _ = self._line_axis_overlap_ratio_and_endpoint_gap(virtual_line, road_line)
            if overlap_ratio < float(min_axis_overlap_ratio):
                continue

            covered, coverage = self._virtual_line_covered_by_cluster_support(
                road_line,
                [{"source": "proposal", "line": virtual_line}],
                parallel_axis_deg=parallel_axis_deg,
                max_lateral_gap_m=max_lateral_gap_m,
                support_width_m=covered_width_m,
                min_covered_ratio=min_covered_ratio,
                min_support_length_m=min_road_len_m,
                sample_step_m=sample_step_m,
                ignore_head_m=0.0,
                ignore_tail_m=0.0,
            )
            if not covered:
                continue
            matches.append({
                "entry": entry,
                "coverage": float(coverage),
                "angle_gap": float(angle_gap),
                "lateral_gap_m": float(lateral_gap),
                "overlap_ratio": float(overlap_ratio),
            })

        matches.sort(key=lambda item: (
            -item["coverage"],
            item["lateral_gap_m"],
            self._line_length_m(item["entry"].get("line")),
        ))
        return matches

    def _graph_connected_existing_corridor_dominating_virtual(
            self,
            virtual_line,
            road_entries,
            parallel_axis_deg=12.0,
            max_lateral_gap_m=8.0,
            min_axis_overlap_ratio=0.55,
            covered_width_m=6.0,
            min_covered_ratio=0.8,
            sample_step_m=1.5,
            min_length_ratio=0.85,
            min_edge_count=2,
    ):
        if virtual_line is None or virtual_line.is_empty:
            return None
        virtual_len_m = self._line_length_m(virtual_line)
        if virtual_len_m <= 1e-6:
            return None

        best = None
        for entry in road_entries:
            corridor = self._graph_connected_corridor_for_road_entry(
                seed_entry=entry,
                road_entries=road_entries,
                ref_line=virtual_line,
                parallel_axis_deg=parallel_axis_deg,
                max_lateral_gap_m=max_lateral_gap_m,
                min_axis_overlap_ratio=min_axis_overlap_ratio,
                min_corridor_length_m=virtual_len_m * float(min_length_ratio),
                min_edge_count=min_edge_count,
            )
            if corridor is None:
                continue
            covered, coverage = self._virtual_line_covered_by_cluster_support(
                virtual_line,
                [{"source": "road", "line": item["line"]} for item in corridor["entries"]],
                parallel_axis_deg=max(float(parallel_axis_deg) * 3.0, 36.0),
                max_lateral_gap_m=max(float(max_lateral_gap_m) * 1.5, float(covered_width_m)),
                support_width_m=covered_width_m,
                min_covered_ratio=min_covered_ratio,
                min_support_length_m=5.0,
                sample_step_m=sample_step_m,
                ignore_head_m=0.0,
                ignore_tail_m=0.0,
            )
            if not covered:
                continue
            candidate = {
                "entries": corridor["entries"],
                "coverage": float(coverage),
                "corridor_length_m": float(corridor["length_m"]),
                "virtual_length_m": float(virtual_len_m),
                "edge_count": int(len(corridor["entries"])),
            }
            if best is None or (
                    candidate["coverage"],
                    candidate["corridor_length_m"],
                    candidate["edge_count"],
            ) > (
                    best["coverage"],
                    best["corridor_length_m"],
                    best["edge_count"],
            ):
                best = candidate
        return best

    def _graph_connected_corridor_for_road_entry(
            self,
            seed_entry,
            road_entries,
            ref_line,
            parallel_axis_deg=12.0,
            max_lateral_gap_m=8.0,
            min_axis_overlap_ratio=0.55,
            min_corridor_length_m=0.0,
            min_edge_count=2,
    ):
        if not seed_entry or ref_line is None or ref_line.is_empty:
            return None

        by_key = {}
        node_to_keys = defaultdict(list)
        for entry in road_entries:
            edge_key = tuple(entry.get("edge_key")) if entry.get("edge_key") is not None else None
            line = entry.get("line")
            if edge_key is None or line is None or line.is_empty:
                continue
            if not self._road_entry_is_corridor_compatible_with_line(
                    entry,
                    ref_line,
                    parallel_axis_deg=parallel_axis_deg,
                    max_lateral_gap_m=max_lateral_gap_m,
                    min_axis_overlap_ratio=min_axis_overlap_ratio,
            ):
                continue
            by_key[edge_key] = entry
            u = tuple(entry.get("u")) if entry.get("u") is not None else tuple(line.coords[0])
            v = tuple(entry.get("v")) if entry.get("v") is not None else tuple(line.coords[-1])
            node_to_keys[u].append(edge_key)
            node_to_keys[v].append(edge_key)

        seed_key = tuple(seed_entry.get("edge_key")) if seed_entry.get("edge_key") is not None else None
        if seed_key not in by_key:
            return None

        visited = set()
        stack = [seed_key]
        while stack:
            edge_key = stack.pop()
            if edge_key in visited:
                continue
            visited.add(edge_key)
            entry = by_key[edge_key]
            line = entry.get("line")
            endpoints = [
                tuple(entry.get("u")) if entry.get("u") is not None else tuple(line.coords[0]),
                tuple(entry.get("v")) if entry.get("v") is not None else tuple(line.coords[-1]),
            ]
            for node in endpoints:
                for next_key in node_to_keys.get(node, []):
                    if next_key not in visited:
                        stack.append(next_key)

        entries = [by_key[key] for key in visited]
        if len(entries) < int(min_edge_count):
            return None
        total_len = sum(self._line_length_m(entry["line"]) for entry in entries)
        if total_len < float(min_corridor_length_m):
            return None
        return {
            "entries": entries,
            "length_m": float(total_len),
        }

    def _road_entry_is_corridor_compatible_with_line(
            self,
            entry,
            ref_line,
            parallel_axis_deg=12.0,
            max_lateral_gap_m=8.0,
            min_axis_overlap_ratio=0.55,
    ):
        line = entry.get("line")
        if line is None or line.is_empty:
            return False
        if self._line_lateral_gap_m(ref_line, line) > max(float(max_lateral_gap_m) * 1.5, 10.0):
            return False
        angle_gap = self._line_angle_difference(ref_line, line)
        overlap_ratio, endpoint_gap = self._line_axis_overlap_ratio_and_endpoint_gap(ref_line, line)
        if angle_gap <= max(float(parallel_axis_deg) * 2.0, 24.0) and overlap_ratio >= float(min_axis_overlap_ratio) * 0.5:
            return True
        return endpoint_gap <= 18.0 and angle_gap <= max(float(parallel_axis_deg) * 2.5, 30.0)

    def _parallel_corridor_support_entries(
            self,
            proposals,
            road_entries,
            exclude_proposal_idx=None,
            exclude_road_edge_keys=None,
            exclude_source_group=None,
    ):
        exclude_road_edge_keys = set(exclude_road_edge_keys or [])
        entries = []
        for entry in road_entries:
            edge_key = tuple(entry.get("edge_key")) if entry.get("edge_key") is not None else None
            if edge_key is not None and edge_key in exclude_road_edge_keys:
                continue
            line = entry.get("line")
            if line is None or line.is_empty:
                continue
            entries.append({
                "source": "road",
                "line": line,
                "edge_key": edge_key,
                "type": entry.get("type"),
                "id": entry.get("id"),
            })
        for prop_idx, proposal in enumerate(proposals):
            if exclude_proposal_idx is not None and prop_idx == int(exclude_proposal_idx):
                continue
            source_group = self._proposal_source_group(proposal)
            if exclude_source_group is not None and source_group == exclude_source_group:
                continue
            line = self._proposal_line(proposal)
            if line is None or line.is_empty:
                continue
            entries.append({
                "source": "proposal",
                "proposal_idx": prop_idx,
                "candidate_origin": proposal.get("candidate_origin", "real"),
                "source_group": source_group,
                "line": line,
            })
        return entries

    def _parallel_corridor_bundle_metrics(
            self,
            ref_line,
            support_entries,
            parallel_axis_deg=12.0,
            max_lateral_gap_m=8.0,
            min_axis_overlap_ratio=0.55,
            max_axis_gap_m=18.0,
    ):
        if ref_line is None or ref_line.is_empty:
            return {
                "entries": [],
                "length_m": 0.0,
                "sources": set(),
            }

        matched = []
        for entry in support_entries:
            line = entry.get("line")
            if line is None or line.is_empty:
                continue
            if self._line_angle_difference(ref_line, line) > float(parallel_axis_deg):
                continue
            if self._line_lateral_gap_m(ref_line, line) > float(max_lateral_gap_m):
                continue
            overlap_ratio, endpoint_gap = self._line_axis_overlap_ratio_and_endpoint_gap(ref_line, line)
            if overlap_ratio < float(min_axis_overlap_ratio) and endpoint_gap > float(max_axis_gap_m):
                continue
            matched.append(entry)

        if not matched:
            return {
                "entries": [],
                "length_m": 0.0,
                "sources": set(),
            }

        ref_lat = float(ref_line.centroid.y)
        geoms_xy = []
        for entry in matched:
            coords = list(entry["line"].coords)
            if len(coords) < 2:
                continue
            geom_xy = LineString(self._to_local_xy(coords, ref_lat=ref_lat))
            if not geom_xy.is_empty and geom_xy.length > 1e-6:
                geoms_xy.append(geom_xy)
        bundle_len = float(unary_union(geoms_xy).length) if geoms_xy else 0.0
        return {
            "entries": matched,
            "length_m": bundle_len,
            "sources": {str(entry.get("source", "")) for entry in matched},
        }

    def _virtual_link_dominated_by_existing_corridor(
            self,
            virtual_line,
            support_entries,
            parallel_axis_deg=12.0,
            max_lateral_gap_m=8.0,
            min_axis_overlap_ratio=0.55,
            covered_width_m=6.0,
            min_covered_ratio=0.8,
            sample_step_m=1.5,
            min_length_ratio=1.05,
    ):
        if virtual_line is None or virtual_line.is_empty:
            return False, {}
        virtual_len_m = self._line_length_m(virtual_line)
        if virtual_len_m <= 1e-6:
            return False, {}

        bundle = self._parallel_corridor_bundle_metrics(
            virtual_line,
            support_entries,
            parallel_axis_deg=parallel_axis_deg,
            max_lateral_gap_m=max_lateral_gap_m,
            min_axis_overlap_ratio=min_axis_overlap_ratio,
        )
        if bundle["length_m"] < virtual_len_m * float(min_length_ratio):
            return False, {}

        covered, coverage = self._virtual_line_covered_by_cluster_support(
            virtual_line,
            bundle["entries"],
            parallel_axis_deg=parallel_axis_deg,
            max_lateral_gap_m=max_lateral_gap_m,
            support_width_m=covered_width_m,
            min_covered_ratio=min_covered_ratio,
            min_support_length_m=5.0,
            sample_step_m=sample_step_m,
            ignore_head_m=0.0,
            ignore_tail_m=0.0,
        )
        if not covered:
            return False, {}
        return True, {
            "coverage": float(coverage),
            "corridor_length_m": float(bundle["length_m"]),
            "virtual_length_m": float(virtual_len_m),
            "sources": sorted(bundle["sources"]),
        }

    def _virtual_line_covered_by_cluster_support(
            self,
            virtual_line,
            support_entries,
            parallel_axis_deg=12.0,
            max_lateral_gap_m=8.0,
            min_axis_overlap_ratio=0.15,
            support_width_m=6.0,
            min_covered_ratio=0.8,
            min_support_length_m=8.0,
            sample_step_m=1.5,
            ignore_head_m=2.0,
            ignore_tail_m=2.0,
    ):
        if virtual_line is None or virtual_line.is_empty or not support_entries:
            return False, 0.0

        virtual_len_m = self._line_length_m(virtual_line)
        if virtual_len_m < max(3.0, float(min_support_length_m)):
            return False, 0.0

        ref_lat = float(virtual_line.centroid.y)
        virtual_xy = LineString(self._to_local_xy(list(virtual_line.coords), ref_lat=ref_lat))
        if virtual_xy.is_empty or virtual_xy.length < 1e-6:
            return False, 0.0

        support_geoms = []
        for entry in support_entries:
            line = entry.get("line")
            if line is None or line.is_empty:
                continue
            if self._line_length_m(line) < float(min_support_length_m):
                continue
            if self._line_angle_difference(virtual_line, line) > float(parallel_axis_deg):
                continue
            if self._line_lateral_gap_m(virtual_line, line) > float(max_lateral_gap_m):
                continue
            overlap_ratio, _ = self._line_axis_overlap_ratio_and_endpoint_gap(virtual_line, line)
            # Endpoint-adjacent segments from the same road can sit inside the
            # support buffer without actually covering the virtual extension.
            if overlap_ratio < float(min_axis_overlap_ratio):
                continue
            support_xy = LineString(self._to_local_xy(list(line.coords), ref_lat=ref_lat))
            if support_xy.is_empty or support_xy.length < 1e-6:
                continue
            support_geoms.append(support_xy)

        if not support_geoms:
            return False, 0.0

        support_bundle = unary_union(support_geoms)
        start_m = min(float(ignore_head_m), virtual_xy.length * 0.15)
        end_m = virtual_xy.length - min(float(ignore_tail_m), virtual_xy.length * 0.10)
        if end_m <= start_m + 1e-6:
            start_m = 0.0
            end_m = virtual_xy.length

        n_samples = max(5, int((end_m - start_m) / max(0.5, float(sample_step_m))) + 1)
        covered = 0
        for sample_idx in range(n_samples):
            if n_samples == 1:
                dist_m = start_m
            else:
                dist_m = start_m + (end_m - start_m) * (sample_idx / float(n_samples - 1))
            point = virtual_xy.interpolate(dist_m)
            if point.distance(support_bundle) <= float(support_width_m):
                covered += 1

        covered_ratio = covered / float(n_samples)
        return covered_ratio >= float(min_covered_ratio), float(covered_ratio)

    def _are_virtual_links_redundant(
            self,
            line1,
            line2,
            parallel_axis_deg=12.0,
            max_lateral_gap_m=8.0,
            min_axis_overlap_ratio=0.55,
    ):
        if line1 is None or line2 is None or line1.is_empty or line2.is_empty:
            return False

        angle_gap = self._line_angle_difference(line1, line2)
        if angle_gap > float(parallel_axis_deg):
            return False

        lateral_gap = self._line_lateral_gap_m(line1, line2)
        if lateral_gap > float(max_lateral_gap_m):
            return False

        overlap_ratio, _ = self._line_axis_overlap_ratio_and_endpoint_gap(line1, line2)
        return overlap_ratio >= float(min_axis_overlap_ratio)

    def _line_axis_overlap_ratio_and_endpoint_gap(self, ref_line, other_line):
        ref_coords = list(ref_line.coords)
        other_coords = list(other_line.coords)
        if len(ref_coords) < 2 or len(other_coords) < 2:
            return 0.0, float("inf")

        ref_lat = float((ref_line.centroid.y + other_line.centroid.y) * 0.5)
        ref_xy = self._to_local_xy(ref_coords, ref_lat=ref_lat)
        other_xy = self._to_local_xy(other_coords, ref_lat=ref_lat)
        axis = np.array([ref_xy[-1][0] - ref_xy[0][0], ref_xy[-1][1] - ref_xy[0][1]], dtype=float)
        norm = float(np.linalg.norm(axis))
        if norm < 1e-6:
            return 0.0, float("inf")
        axis = axis / norm

        def project_interval(points):
            vals = [float(np.dot(np.array(pt, dtype=float) - np.array(ref_xy[0], dtype=float), axis)) for pt in points]
            return min(vals), max(vals)

        r0, r1 = project_interval(ref_xy)
        o0, o1 = project_interval(other_xy)
        ref_len = max(1e-6, r1 - r0)
        other_len = max(1e-6, o1 - o0)
        overlap = max(0.0, min(r1, o1) - max(r0, o0))
        overlap_ratio = overlap / min(ref_len, other_len)
        if overlap > 0:
            endpoint_gap = 0.0
        else:
            endpoint_gap = min(abs(o0 - r1), abs(r0 - o1))
        return float(overlap_ratio), float(endpoint_gap)

    def _suppress_small_structures(self, proposals):
        if not proposals:
            return proposals

        kept = proposals[:]
        road_actions = []
        deleted_road_edge_keys = set()
        ever_shared_edge_mode = False
        post_shared_single_delete_used = False
        stable = False
        while not stable:
            if not kept:
                break
            stable = True
            # Restrict polygonization to local original and proposed edges.
            proposal_lines = [self._proposal_line(p) for p in kept]
            road_entries = [
                entry for entry in self._get_local_road_entries(kept)
                if tuple(entry.get("edge_key")) not in deleted_road_edge_keys
            ]
            road_lines = [entry["line"] for entry in road_entries]
            merged = unary_union(road_lines + proposal_lines)
            polygons = list(polygonize(merged))

            cycle_items = []
            boundary_edge_usage = defaultdict(int)
            for polygon in polygons:
                area_m2 = self._polygon_area_m2(polygon)
                if area_m2 <= 1.0 or area_m2 > 400.0:
                    continue
                # Identify boundaries formed by proposed links.
                proposal_indices = [
                    idx for idx, line in enumerate(proposal_lines)
                    if self._line_contributes_to_boundary(polygon.boundary, line)
                ]
                boundary_roads = [
                    entry for entry in road_entries
                    if self._road_entry_contributes_to_boundary(polygon.boundary, entry)
                ]
                road_count = len(boundary_roads)
                is_small_proposal_cycle = len(proposal_indices) >= 3
                is_small_mixed_cycle = len(proposal_indices) >= 1 and road_count >= 1

                if not (is_small_proposal_cycle or is_small_mixed_cycle):
                    continue

                boundary_keys = set()
                for idx in proposal_indices:
                    boundary_keys.add((
                        "proposal",
                        canonical_edge_key(tuple(kept[idx]["base_node"]), tuple(kept[idx]["target_node"]))
                    ))
                for entry in boundary_roads:
                    edge_key = entry.get("edge_key")
                    if edge_key is not None:
                        boundary_keys.add(("road", tuple(edge_key)))
                for key in boundary_keys:
                    boundary_edge_usage[key] += 1
                cycle_items.append({
                    "polygon": polygon,
                    "area_m2": area_m2,
                    "proposal_indices": proposal_indices,
                    "boundary_roads": boundary_roads,
                    "boundary_keys": boundary_keys,
                })

            shared_edge_mode = any(count > 1 for count in boundary_edge_usage.values())
            post_shared_single_delete = False
            if shared_edge_mode:
                ever_shared_edge_mode = True
                print(
                    "      [Cluster Small-Structure Guard] "
                    "Shared-edge cycles detected; using iterative one-deletion mode."
                )
                shared_keys = {
                    key for key, count in boundary_edge_usage.items()
                    if count > 1
                }
                cycle_items = [
                    item for item in cycle_items
                    if item.get("boundary_keys", set()) & shared_keys
                ]
            elif ever_shared_edge_mode:
                if post_shared_single_delete_used:
                    print(
                        "      [Cluster Small-Structure Guard] "
                        "Shared-edge cleanup and one final non-shared deletion pass completed."
                    )
                    break
                post_shared_single_delete = True
                post_shared_single_delete_used = True
                print(
                    "      [Cluster Small-Structure Guard] "
                    "Shared-edge cleanup reached a fixed point; running one final "
                    "non-shared cycle deletion pass."
                )

            for cycle_item in cycle_items:
                polygon = cycle_item["polygon"]
                area_m2 = cycle_item["area_m2"]
                proposal_indices = cycle_item["proposal_indices"]
                boundary_roads = cycle_item["boundary_roads"]

                proposal_candidates = [
                    {
                        "type": "proposal",
                        "idx": idx,
                        "base_score": self._proposal_cycle_removal_score(kept[idx]),
                        "role_score": self._proposal_cycle_role_score(
                            proposal_idx=idx,
                            proposals=kept,
                            cycle_proposal_indices=proposal_indices,
                            boundary_roads=boundary_roads,
                        ),
                        "action": kept[idx].get("suggested_action_input", str(idx)),
                        "length_m": float(round(self._proposal_length_m(kept[idx]), 3)),
                    }
                    for idx in proposal_indices
                ]
                for item in proposal_candidates:
                    item["score"] = float(item["base_score"] + item["role_score"])
                road_candidates = self._replaceable_boundary_road_candidates(
                    boundary_roads=boundary_roads,
                    proposal_lines=[proposal_lines[idx] for idx in proposal_indices],
                    proposals=kept,
                    cycle_proposal_indices=proposal_indices,
                )

                anchor_resolution = self._resolve_cycle_by_anchor_paths(
                    proposals=kept,
                    cycle_proposal_indices=proposal_indices,
                    boundary_roads=boundary_roads,
                )
                if (
                        isinstance(anchor_resolution, dict)
                        and anchor_resolution.get("strategy") == "multi_anchor_keep_all_supported"
                ):
                    road_actions.append({
                        "resolution": "protect_small_cycle_all_edges_supported",
                        "strategy": anchor_resolution.get("strategy"),
                        "anchor_count": anchor_resolution.get("anchor_count"),
                        "cycle_area_m2": float(round(area_m2, 3)),
                        "shared_edge_iterative_mode": bool(shared_edge_mode),
                        "post_shared_single_delete": bool(post_shared_single_delete),
                        "proposal_actions": [
                            kept[idx].get("suggested_action_input", str(idx))
                            for idx in proposal_indices
                        ],
                        "removed_actions": [],
                        "removed_original_edges": [],
                        "path_scores": anchor_resolution.get("path_scores", {}),
                        "edge_support": anchor_resolution.get("edge_support", {}),
                    })
                    continue

                anchor_drop_indices = set(
                    anchor_resolution.get("drop_proposal_indices", [])
                    if isinstance(anchor_resolution, dict) else []
                )
                anchor_drop_roads = (
                    anchor_resolution.get("drop_road_entries", [])
                    if isinstance(anchor_resolution, dict) else []
                )
                if anchor_drop_indices or anchor_drop_roads:
                    allowed_separate_nodes = []
                    if (
                            isinstance(anchor_resolution, dict)
                            and anchor_resolution.get("strategy") == "multi_anchor_drop_branch_node_edges"
                            and anchor_resolution.get("branch_anchor")
                    ):
                        allowed_separate_nodes = [tuple(anchor_resolution["branch_anchor"])]
                    if not self._edge_deletion_preserves_local_connectivity(
                            proposals=kept,
                            proposal_indices=proposal_indices,
                            boundary_roads=boundary_roads,
                            drop_proposal_indices=anchor_drop_indices,
                            drop_road_entries=anchor_drop_roads,
                            allowed_separate_nodes=allowed_separate_nodes,
                    ):
                        print(
                            "      [Cluster Small-Structure Guard] "
                            "Skipped anchor-path deletion because it would break local connectivity."
                        )
                        anchor_drop_indices = set()
                        anchor_drop_roads = []

                if anchor_drop_indices or anchor_drop_roads:
                    if shared_edge_mode:
                        if anchor_drop_indices:
                            first_idx = sorted(anchor_drop_indices)[0]
                            first_key = canonical_edge_key(
                                tuple(kept[first_idx]["base_node"]),
                                tuple(kept[first_idx]["target_node"]),
                            )
                            anchor_drop_indices = {
                                idx for idx in anchor_drop_indices
                                if canonical_edge_key(
                                    tuple(kept[idx]["base_node"]),
                                    tuple(kept[idx]["target_node"]),
                                ) == first_key
                            }
                            anchor_drop_roads = []
                        elif anchor_drop_roads:
                            anchor_drop_roads = [
                                sorted(
                                    anchor_drop_roads,
                                    key=lambda entry: (
                                        self._line_length_m(entry.get("line")),
                                        str(entry.get("edge_key")),
                                    ),
                                )[0]
                            ]

                    removed_actions = [
                        kept[idx].get("suggested_action_input", str(idx))
                        for idx in sorted(anchor_drop_indices)
                    ]
                    removed_original_edges = [
                        self._serialize_road_entry_for_deletion(entry)
                        for entry in anchor_drop_roads
                    ]
                    self._latest_original_edge_deletions.extend(removed_original_edges)
                    road_actions.append({
                        "resolution": "delete_proposal_path_by_anchor_continuity",
                        "strategy": anchor_resolution.get("strategy"),
                        "anchor_count": anchor_resolution.get("anchor_count"),
                        "cycle_area_m2": float(round(area_m2, 3)),
                        "shared_edge_iterative_mode": bool(shared_edge_mode),
                        "post_shared_single_delete": bool(post_shared_single_delete),
                        "proposal_actions": [
                            kept[idx].get("suggested_action_input", str(idx))
                            for idx in proposal_indices
                        ],
                        "removed_actions": removed_actions,
                        "removed_original_edges": removed_original_edges,
                        "path_scores": anchor_resolution.get("path_scores", {}),
                        "edge_support": anchor_resolution.get("edge_support", {}),
                        "branch_anchor": anchor_resolution.get("branch_anchor"),
                        "branch_anchor_external_count": anchor_resolution.get("branch_anchor_external_count"),
                        "branch_anchor_incident_support": anchor_resolution.get("branch_anchor_incident_support"),
                        "branch_keep_nodes": anchor_resolution.get("branch_keep_nodes"),
                    })
                    for idx in sorted(anchor_drop_indices, reverse=True):
                        kept.pop(idx)
                    for entry in anchor_drop_roads:
                        edge_key = entry.get("edge_key")
                        if edge_key is not None:
                            deleted_road_edge_keys.add(tuple(edge_key))
                    print(
                        "      [Cluster Small-Structure Guard] "
                        f"Removed {len(anchor_drop_indices)} proposal(s) and "
                        f"{len(removed_original_edges)} original edge(s) by anchor-path continuity."
                    )
                    if (
                            anchor_drop_indices
                            or (shared_edge_mode and anchor_drop_roads)
                            or (post_shared_single_delete and anchor_drop_roads)
                    ):
                        stable = False
                        break
                    continue

                best_proposal = max(
                    proposal_candidates,
                    key=lambda item: (item["role_score"], item["score"], -item["length_m"])
                ) if proposal_candidates else None
                best_road = road_candidates[0] if road_candidates else None

                if best_road and (best_proposal is None or best_road["total_score"] >= best_proposal["score"]):
                    _log.debug(
                        "      [Cluster Small-Structure Guard] "
                        f"Protected original edge fid={best_road.get('fid')} from heuristic deletion; "
                        "original-road deletion now requires anchor-path continuity evidence."
                    )
                    if best_proposal is None:
                        continue

                if best_proposal is None:
                    continue

                if not self._edge_deletion_preserves_local_connectivity(
                        proposals=kept,
                        proposal_indices=proposal_indices,
                        boundary_roads=boundary_roads,
                        drop_proposal_indices={best_proposal["idx"]},
                        drop_road_entries=[],
                ):
                    print(
                        "      [Cluster Small-Structure Guard] "
                        "Skipped proposal deletion because it would break local connectivity."
                    )
                    continue

                removed_action = kept[best_proposal["idx"]].get(
                    "suggested_action_input",
                    str(best_proposal["idx"]),
                )
                road_actions.append({
                    "resolution": "delete_proposal_by_cycle_heuristic",
                    "cycle_area_m2": float(round(area_m2, 3)),
                    "shared_edge_iterative_mode": bool(shared_edge_mode),
                    "post_shared_single_delete": bool(post_shared_single_delete),
                    "proposal_actions": [
                        kept[idx].get("suggested_action_input", str(idx))
                        for idx in proposal_indices
                    ],
                    "removed_actions": [removed_action],
                    "removed_original_edges": [],
                    "proposal_score": float(round(best_proposal["score"], 3)),
                    "proposal_role_score": float(round(best_proposal["role_score"], 3)),
                    "proposal_length_m": float(best_proposal["length_m"]),
                })
                kept.pop(best_proposal["idx"])
                stable = False
                break
        self._latest_small_structure_actions.extend(road_actions)
        return kept

    def _suppress_parallel_bridge_links_unified(self, proposals, use_trajectory_protection=True):
        """
        Experimental unified bridge suppression. It leaves the production
        split proposal/original-road implementation untouched, but evaluates
        accepted proposals and original roads as edges in one temporary graph.
        """
        use_trajectory_protection = bool(use_trajectory_protection) and is_traj_flow_enabled()
        road_graph = self.env.get_road_graph()
        if road_graph is None or not proposals:
            return proposals

        removed = []
        removed_indices = set()
        removed_edge_keys = set()
        removed_road_entries = []
        removed_road_keys = set()
        records = self._unified_bridge_candidate_records(proposals, road_graph)

        for record in sorted(
                records,
                key=lambda item: (
                        self._line_length_m(item.get("line")),
                        0 if item.get("source") == "proposal" else 1,
                        int(item.get("idx", -1)) if item.get("idx") is not None else 10**9,
                        str(item.get("edge_key")),
                )
        ):
            source = record.get("source")
            if source == "proposal":
                idx = int(record["idx"])
                edge_key = record.get("edge_key")
                if idx in removed_indices:
                    continue
                if edge_key in removed_edge_keys:
                    removed.append(record["proposal"])
                    removed_indices.add(idx)
                    continue
            elif source == "road":
                edge_key = record.get("edge_key")
                if edge_key is None or edge_key in removed_road_keys:
                    continue
            else:
                continue

            if not self._is_unified_parallel_corridor_bridge(
                    record,
                    proposals,
                    road_graph,
                    removed_proposal_indices=removed_indices,
                    removed_road_edge_keys=removed_road_keys,
            ):
                continue

            if self._unified_bridge_has_external_continuation(
                    record,
                    proposals,
                    road_graph,
                    removed_proposal_indices=removed_indices,
                    removed_road_edge_keys=removed_road_keys,
            ):
                continue

            if source == "road" and self._road_edge_is_junction_connectivity_link(
                    record.get("entry"),
                    road_graph,
                    excluded_road_edge_keys=removed_road_keys | {record.get("edge_key")},
            ):
                continue

            if use_trajectory_protection:
                if source == "proposal":
                    supported, support_reason = self._proposal_has_directional_trajectory_support(record["proposal"])
                    if supported:
                        record["proposal"]["cluster_parallel_bridge_veto_reason"] = support_reason
                        continue
                elif source == "road":
                    pseudo = {
                        "base_node": list(record["base"]),
                        "target_node": list(record["target"]),
                    }
                    supported, _ = self._proposal_has_directional_trajectory_support(pseudo)
                    if supported:
                        continue

            if source == "proposal":
                removed.append(record["proposal"])
                removed_indices.add(int(record["idx"]))
                removed_edge_keys.add(record.get("edge_key"))
            else:
                removed_road_entries.append(record["entry"])
                removed_road_keys.add(record.get("edge_key"))

        if removed:
            print(
                f"      [Cluster Unified Parallel-Bridge Guard] Removed {len(removed)} proposal(s) "
                f"that connect two nearby parallel corridors."
            )
        if removed_road_entries:
            removed_original_edges = [
                self._serialize_road_entry_for_deletion(entry)
                for entry in removed_road_entries
            ]
            self._latest_original_edge_deletions.extend(removed_original_edges)
            self._latest_small_structure_actions.append({
                "resolution": "delete_unified_parallel_bridge_edges",
                "removed_original_edges": removed_original_edges,
            })
            print(
                f"      [Cluster Unified Parallel-Bridge Guard] Marked {len(removed_road_entries)} "
                "original road edge(s) for deletion."
            )

        return [p for idx, p in enumerate(proposals) if idx not in removed_indices]

    def _unified_bridge_candidate_records(self, proposals, road_graph):
        records = []
        for idx, proposal in enumerate(proposals or []):
            try:
                base = tuple(proposal["base_node"])
                target = tuple(proposal["target_node"])
            except Exception:
                continue
            if base == target:
                continue
            line = self._proposal_line(proposal)
            if line is None or line.is_empty:
                continue
            records.append({
                "source": "proposal",
                "idx": int(idx),
                "proposal": proposal,
                "base": base,
                "target": target,
                "line": line,
                "edge_key": canonical_edge_key(base, target),
                "source_group": self._proposal_source_group(proposal),
            })

        for entry in self._get_local_road_entries(proposals):
            line = entry.get("line")
            coords = list(line.coords) if line is not None and not line.is_empty else []
            if len(coords) < 2:
                continue
            edge_key = tuple(entry.get("edge_key")) if entry.get("edge_key") is not None else canonical_edge_key(tuple(coords[0]), tuple(coords[-1]))
            records.append({
                "source": "road",
                "entry": entry,
                "base": tuple(coords[0]),
                "target": tuple(coords[-1]),
                "line": line,
                "edge_key": edge_key,
                "fid": entry.get("fid"),
            })
        return records

    def _unified_bridge_support_graph(
            self,
            road_graph,
            proposals,
            candidate_record=None,
            removed_proposal_indices=None,
            removed_road_edge_keys=None,
    ):
        support_graph = nx.Graph()
        removed_proposal_indices = {
            int(idx)
            for idx in (removed_proposal_indices or [])
            if idx is not None
        }
        removed_road_edge_keys = {
            tuple(edge_key)
            for edge_key in (removed_road_edge_keys or [])
            if edge_key is not None
        }
        excluded_source_group = None
        if candidate_record is not None:
            if candidate_record.get("source") == "proposal":
                removed_proposal_indices.add(int(candidate_record["idx"]))
                excluded_source_group = candidate_record.get("source_group")
            elif candidate_record.get("source") == "road" and candidate_record.get("edge_key") is not None:
                removed_road_edge_keys.add(tuple(candidate_record["edge_key"]))

        if road_graph is not None:
            for u, v, data in road_graph.edges(data=True):
                u = tuple(u)
                v = tuple(v)
                edge_key = canonical_edge_key(u, v)
                if edge_key in removed_road_edge_keys:
                    continue
                edge_data = dict(data or {})
                edge_data["support_source"] = "road"
                edge_data["edge_key"] = edge_key
                support_graph.add_edge(u, v, **edge_data)

        for idx, proposal in enumerate(proposals or []):
            if idx in removed_proposal_indices:
                continue
            source_group = self._proposal_source_group(proposal)
            if excluded_source_group is not None and source_group == excluded_source_group:
                continue
            try:
                base = tuple(proposal["base_node"])
                target = tuple(proposal["target_node"])
            except Exception:
                continue
            if base == target:
                continue
            edge_key = canonical_edge_key(base, target)
            line = self._proposal_line(proposal)
            if line is None or line.is_empty:
                continue
            edge_data = {
                "geometry": line,
                "support_source": "proposal",
                "proposal_idx": int(idx),
                "source_group": source_group,
                "edge_key": edge_key,
                "type": "proposal_support",
                "id": "proposal_support",
            }
            if support_graph.has_edge(base, target):
                current = support_graph.get_edge_data(base, target, default={}) or {}
                proposal_indices = list(current.get("support_proposal_indices", []))
                proposal_indices.append(int(idx))
                current.update(edge_data)
                current["support_proposal_indices"] = proposal_indices
                support_graph.add_edge(base, target, **current)
            else:
                edge_data["support_proposal_indices"] = [int(idx)]
                support_graph.add_edge(base, target, **edge_data)

        return support_graph

    def _unified_bridge_endpoint_refs(
            self,
            point,
            support_graph,
            min_ref_len_m=8.0,
            corridor_trace_m=40.0,
            corridor_local_turn_deg=30.0,
            corridor_axis_drift_deg=25.0,
            endpoint_node_snap_m=0.25,
    ):
        point = tuple(point)
        anchors = []
        if point in support_graph.nodes():
            anchors.append((point, 0.0))
        for node in support_graph.nodes():
            node = tuple(node)
            if node == point:
                continue
            gap_m = self._node_distance_m(point, node)
            if gap_m <= float(endpoint_node_snap_m):
                anchors.append((node, float(gap_m)))
        if not anchors:
            return []
        anchors.sort(key=lambda item: item[1])

        refs = []
        seen = set()
        for anchor, anchor_gap_m in anchors:
            for nbr in support_graph.neighbors(anchor):
                nbr = tuple(nbr)
                edge_key = canonical_edge_key(anchor, nbr)
                ref_key = (anchor, nbr)
                if ref_key in seen:
                    continue
                seen.add(ref_key)
                data = support_graph.get_edge_data(anchor, nbr, default={}) or {}
                traced_line, traced_edges = self._trace_corridor_ref_line(
                    anchor,
                    nbr,
                    support_graph,
                    max_total_len_m=corridor_trace_m,
                    max_local_turn_deg=corridor_local_turn_deg,
                    max_axis_drift_deg=corridor_axis_drift_deg,
                )
                if traced_line is None or traced_line.is_empty:
                    traced_line = self._edge_line_from_data(anchor, nbr, data)
                    traced_edges = {edge_key}
                length_m = self._line_length_m(traced_line)
                if length_m < float(min_ref_len_m):
                    continue
                refs.append({
                    "source": str(data.get("support_source") or "road"),
                    "edge_key": edge_key,
                    "traced_edge_keys": sorted(traced_edges),
                    "line": traced_line,
                    "distance_m": float(max(anchor_gap_m, self._point_line_distance_m(point, traced_line))),
                    "length_m": float(length_m),
                    "proposal_idx": data.get("proposal_idx"),
                    "source_group": data.get("source_group"),
                    "anchor_node": anchor,
                    "anchor_gap_m": float(anchor_gap_m),
                    "type": data.get("type"),
                    "id": data.get("id"),
                })
        refs.sort(key=lambda item: (item["distance_m"], -item["length_m"]))
        return refs

    def _is_unified_parallel_corridor_bridge(
            self,
            candidate_record,
            proposals,
            road_graph,
            removed_proposal_indices=None,
            removed_road_edge_keys=None,
            parallel_axis_deg=10.0,
            min_parallel_gap_m=4.0,
            max_parallel_gap_m=28.0,
            endpoint_attach_m=6.0,
            min_ref_len_m=8.0,
            min_bridge_corridor_trace_m=40.0,
            min_axis_overlap_ratio=0.45,
            bridge_cross_angle_min_deg=10.0,
            junction_protect_min_bridge_len_m=20.0,
            endpoint_node_snap_m=0.25,
    ):
        candidate_line = candidate_record.get("line")
        if candidate_line is None or candidate_line.is_empty:
            return False
        base = tuple(candidate_record["base"])
        target = tuple(candidate_record["target"])
        support_graph = self._unified_bridge_support_graph(
            road_graph,
            proposals,
            candidate_record=candidate_record,
            removed_proposal_indices=removed_proposal_indices,
            removed_road_edge_keys=removed_road_edge_keys,
        )
        effective_ref_len_m = max(float(min_ref_len_m), float(min_bridge_corridor_trace_m))
        base_refs = self._unified_bridge_endpoint_refs(
            base,
            support_graph,
            min_ref_len_m=effective_ref_len_m,
            corridor_trace_m=min_bridge_corridor_trace_m,
            endpoint_node_snap_m=endpoint_node_snap_m,
        )
        target_refs = self._unified_bridge_endpoint_refs(
            target,
            support_graph,
            min_ref_len_m=effective_ref_len_m,
            corridor_trace_m=min_bridge_corridor_trace_m,
            endpoint_node_snap_m=endpoint_node_snap_m,
        )
        if not base_refs or not target_refs:
            return False

        candidate_len_m = self._line_length_m(candidate_line)
        for base_ref in base_refs:
            for target_ref in target_refs:
                if (
                        base_ref["distance_m"] > float(endpoint_attach_m)
                        or target_ref["distance_m"] > float(endpoint_attach_m)
                ):
                    continue
                base_edges = set(base_ref.get("traced_edge_keys") or [])
                target_edges = set(target_ref.get("traced_edge_keys") or [])
                if base_edges and target_edges and base_edges.intersection(target_edges):
                    continue
                if (
                        base_ref.get("source") == "proposal"
                        and target_ref.get("source") == "proposal"
                        and base_ref.get("proposal_idx") == target_ref.get("proposal_idx")
                ):
                    continue

                angle_gap = self._line_angle_difference(base_ref["line"], target_ref["line"])
                if angle_gap > float(parallel_axis_deg):
                    continue
                lateral_gap = self._line_lateral_gap_m(base_ref["line"], target_ref["line"])
                if lateral_gap < float(min_parallel_gap_m) or lateral_gap > float(max_parallel_gap_m):
                    continue
                overlap_ratio, _ = self._line_axis_overlap_ratio_and_endpoint_gap(
                    base_ref["line"],
                    target_ref["line"],
                )
                if overlap_ratio < float(min_axis_overlap_ratio):
                    continue
                candidate_base_angle = self._line_angle_difference(candidate_line, base_ref["line"])
                candidate_target_angle = self._line_angle_difference(candidate_line, target_ref["line"])
                if min(candidate_base_angle, candidate_target_angle) < float(bridge_cross_angle_min_deg):
                    continue
                if candidate_len_m >= float(junction_protect_min_bridge_len_m):
                    if self._parallel_bridge_is_junction_internal_connection(
                            base,
                            target,
                            base_ref,
                            target_ref,
                            road_graph,
                    ):
                        continue
                return True
        return False

    def _unified_bridge_has_external_continuation(
            self,
            candidate_record,
            proposals,
            road_graph,
            removed_proposal_indices=None,
            removed_road_edge_keys=None,
            extension_angle_deg=10.0,
            min_extension_len_m=8.0,
            max_extension_trace_m=40.0,
            max_local_turn_deg=30.0,
            max_axis_drift_deg=25.0,
            endpoint_node_snap_m=0.25,
    ):
        candidate_line = candidate_record.get("line")
        if candidate_line is None or candidate_line.is_empty:
            return False
        base = tuple(candidate_record["base"])
        target = tuple(candidate_record["target"])

        def _build_extension_graph():
            support_graph = nx.Graph()
            removed_indices = {
                int(idx)
                for idx in (removed_proposal_indices or [])
                if idx is not None
            }
            removed_road_keys = {
                tuple(edge_key)
                for edge_key in (removed_road_edge_keys or [])
                if edge_key is not None
            }
            candidate_edge_key = tuple(candidate_record["edge_key"]) if candidate_record.get("edge_key") is not None else None
            if candidate_record.get("source") == "proposal":
                removed_indices.add(int(candidate_record["idx"]))
            elif candidate_record.get("source") == "road" and candidate_record.get("edge_key") is not None:
                removed_road_keys.add(tuple(candidate_record["edge_key"]))

            if road_graph is not None:
                for u, v, data in road_graph.edges(data=True):
                    u = tuple(u)
                    v = tuple(v)
                    edge_key = canonical_edge_key(u, v)
                    if edge_key in removed_road_keys or edge_key == candidate_edge_key:
                        continue
                    edge_data = dict(data or {})
                    edge_data["support_source"] = "road"
                    edge_data["edge_key"] = edge_key
                    support_graph.add_edge(u, v, **edge_data)

            for idx, proposal in enumerate(proposals or []):
                if idx in removed_indices:
                    continue
                try:
                    proposal_base = tuple(proposal["base_node"])
                    proposal_target = tuple(proposal["target_node"])
                except Exception:
                    continue
                if proposal_base == proposal_target:
                    continue
                edge_key = canonical_edge_key(proposal_base, proposal_target)
                if edge_key == candidate_edge_key:
                    continue
                line = self._proposal_line(proposal)
                if line is None or line.is_empty:
                    continue
                support_graph.add_edge(proposal_base, proposal_target, **{
                    "geometry": line,
                    "support_source": "proposal",
                    "proposal_idx": int(idx),
                    "source_group": self._proposal_source_group(proposal),
                    "edge_key": edge_key,
                    "type": "proposal_support",
                    "id": "proposal_support",
                })
            return support_graph

        def _endpoint_has_continuation(endpoint, inward_endpoint, support_graph):
            endpoint = tuple(endpoint)
            inward_endpoint = tuple(inward_endpoint)
            anchors = []
            if endpoint in support_graph.nodes():
                anchors.append((endpoint, 0.0))
            for node in support_graph.nodes():
                node = tuple(node)
                if node == endpoint:
                    continue
                gap_m = self._node_distance_m(endpoint, node)
                if gap_m <= float(endpoint_node_snap_m):
                    anchors.append((node, float(gap_m)))
            if not anchors:
                return False

            anchors.sort(key=lambda item: item[1])
            for anchor, _ in anchors:
                ref_lat = float(anchor[1])
                expected_vec = self._coord_vector_m(inward_endpoint, anchor, ref_lat=ref_lat)
                if np.linalg.norm(expected_vec) < 1e-9:
                    continue
                for nbr in support_graph.neighbors(anchor):
                    nbr = tuple(nbr)
                    first_vec = self._coord_vector_m(anchor, nbr, ref_lat=ref_lat)
                    if self._directed_vector_angle_diff(expected_vec, first_vec) > float(extension_angle_deg):
                        continue
                    side_nodes, _ = self._trace_corridor_side_nodes(
                        prev=anchor,
                        cur=nbr,
                        anchor=anchor,
                        initial_axis_vec=expected_vec,
                        road_graph=support_graph,
                        max_len_m=max_extension_trace_m,
                        max_local_turn_deg=max_local_turn_deg,
                        max_axis_drift_deg=max_axis_drift_deg,
                        max_steps=12,
                    )
                    path_nodes = [anchor] + list(side_nodes)
                    if len(path_nodes) < 2:
                        continue
                    line = self._line_from_graph_node_path(path_nodes, support_graph)
                    length_m = self._line_length_m(line)
                    if length_m < float(min_extension_len_m):
                        continue
                    coords = list(line.coords)
                    overall_vec = self._coord_vector_m(coords[0], coords[-1], ref_lat=ref_lat)
                    if self._directed_vector_angle_diff(expected_vec, overall_vec) <= float(extension_angle_deg):
                        return True
            return False

        extension_graph = _build_extension_graph()
        return (
                _endpoint_has_continuation(base, target, extension_graph)
                or _endpoint_has_continuation(target, base, extension_graph)
        )

    def _proposal_has_directional_trajectory_support(
            self,
            proposal,
            min_matched_trajs=3,
            min_coverage_ratio=0.25,
            min_verified_ratio=0.20,
    ):
        base = tuple(proposal["base_node"])
        target = tuple(proposal["target_node"])
        if base == target:
            return False, "candidate_too_short"

        midpoint = ((base[0] + target[0]) * 0.5, (base[1] + target[1]) * 0.5)
        checks = [
            (base, target, "base"),
            (target, base, "target"),
            (midpoint, target, "midpoint"),
        ]

        threshold_fn = getattr(self.env, "_get_support_profile_thresholds", None)
        thresholds = threshold_fn() if callable(threshold_fn) else {
            "lateral_gate_m": 20.0,
            "point_stride": 2,
            "max_points_per_traj": 120,
            "max_total_points": 5000,
            "min_region_support": 5,
            "center_window_ratio": 0.18,
            "lateral_median_gate": 30.0,
            "lateral_bias_gate": 15.0,
            "directional_angle_gate_deg": 35.0,
            "support_bin_size_m": 4.0,
            "min_support_trajs_for_risk": 6,
            "borrowed_verified_ratio_gate": 0.2,
            "min_coverage_ratio_for_risk": 0.25,
        }

        best_reason = "no_directional_trajectory_support"
        best_profile = None
        for flow_anchor, alignment_target, anchor_label in checks:
            try:
                dominant_flows = self.env.get_dominant_flow_features(flow_anchor)
            except Exception:
                dominant_flows = None
            if isinstance(dominant_flows, str) or not dominant_flows:
                continue

            try:
                _, flow_diff, flow_percent, flow_idx = self.env.get_candidate_flow_alignment(
                    flow_anchor,
                    alignment_target,
                    dominant_flows,
                )
            except Exception:
                continue
            if not (0 <= int(flow_idx) < len(dominant_flows)):
                continue

            support_traj_ids = dominant_flows[int(flow_idx)].get("member_traj_ids", []) or []
            support_traj_ids = [int(tid) for tid in support_traj_ids[:800]]
            if not support_traj_ids:
                continue

            try:
                profile = self.env._analyze_candidate_support_profile(
                    base_node=base,
                    candidate_node=target,
                    support_traj_ids=support_traj_ids,
                    lateral_gate_m=thresholds["lateral_gate_m"],
                    point_stride=thresholds["point_stride"],
                    max_points_per_traj=thresholds["max_points_per_traj"],
                    max_total_points=thresholds["max_total_points"],
                    min_region_support=thresholds["min_region_support"],
                    center_window_ratio=thresholds["center_window_ratio"],
                    lateral_median_gate=thresholds["lateral_median_gate"],
                    lateral_bias_gate=thresholds["lateral_bias_gate"],
                    directional_angle_gate_deg=thresholds["directional_angle_gate_deg"],
                    bin_size_m=thresholds["support_bin_size_m"],
                    min_support_trajs_for_risk=thresholds["min_support_trajs_for_risk"],
                    borrowed_verified_ratio_gate=thresholds["borrowed_verified_ratio_gate"],
                    min_coverage_ratio_for_risk=thresholds["min_coverage_ratio_for_risk"],
                )
            except Exception:
                continue

            matched = int(profile.get("matched_flow_traj_count", 0) or 0)
            coverage = float(profile.get("coverage_ratio_along_candidate", 0.0) or 0.0)
            verified = float(profile.get("verified_support_ratio", 0.0) or 0.0)
            risk = str(profile.get("risk_level", "NOT_USED")).upper()
            verdict_fn = getattr(self.env, "_trajectory_support_verdict", None)
            if callable(verdict_fn):
                verdict, _ = verdict_fn(
                    support_profile=profile,
                    borrowed_risk=risk,
                    use_flow_numeric=True,
                )
            else:
                verdict = ""

            reason = (
                f"anchor={anchor_label}, verdict={verdict}, risk={risk}, "
                f"flow_diff={float(flow_diff):.1f}deg, flow_percent={float(flow_percent):.1f}, "
                f"matched={matched}, coverage={coverage:.3f}, verified={verified:.3f}"
            )
            if best_profile is None or (
                    coverage,
                    verified,
                    matched,
            ) > (
                    float(best_profile.get("coverage_ratio_along_candidate", 0.0) or 0.0),
                    float(best_profile.get("verified_support_ratio", 0.0) or 0.0),
                    int(best_profile.get("matched_flow_traj_count", 0) or 0),
            ):
                best_profile = profile
                best_reason = reason

            if (
                    risk == "LOW"
                    and matched >= int(min_matched_trajs)
                    and coverage >= float(min_coverage_ratio)
                    and verified >= float(min_verified_ratio)
            ):
                return True, f"directional_trajectory_support({reason})"

        return False, best_reason

    def _proposal_removal_preserves_endpoint_connectivity(
            self,
            proposal,
            proposals,
            proposal_idx,
            removed_indices,
            road_graph,
    ):
        base = tuple(proposal["base_node"])
        target = tuple(proposal["target_node"])
        graph = self._build_cluster_noded_graph(
            proposals=proposals,
            drop_proposal_indices=set(removed_indices or []) | {proposal_idx},
        )
        return base in graph.nodes() and target in graph.nodes() and nx.has_path(graph, base, target)

    def _proposal_removal_preserves_endpoint_corridor_attachment(
            self,
            proposal,
            proposals,
            proposal_idx,
            removed_indices,
            road_graph,
            excluded_road_edge_keys=None,
            snap_m=16.0,
            attach_m=6.0,
            min_ref_len_m=8.0,
    ):
        base = tuple(proposal["base_node"])
        target = tuple(proposal["target_node"])

        def _attached_refs(point):
            refs = self._corridor_refs_near_point(
                point,
                proposals,
                proposal_idx,
                road_graph,
                snap_m=snap_m,
                min_ref_len_m=min_ref_len_m,
                excluded_road_edge_keys=excluded_road_edge_keys,
            )
            out = []
            for ref in refs:
                if (
                        ref.get("source") == "proposal"
                        and ref.get("proposal_idx") in set(removed_indices or [])
                ):
                    continue
                if float(ref.get("distance_m", float("inf"))) <= float(attach_m):
                    out.append(ref)
            return out

        return bool(_attached_refs(base)) and bool(_attached_refs(target))

    def _road_removal_preserves_endpoint_corridor_attachment(
            self,
            road_entry,
            proposals,
            road_graph,
            excluded_road_edge_keys=None,
            snap_m=16.0,
            attach_m=6.0,
            min_ref_len_m=8.0,
    ):
        line = road_entry.get("line")
        if line is None or line.is_empty:
            return False
        coords = list(line.coords)
        if len(coords) < 2:
            return False
        endpoints = [tuple(coords[0]), tuple(coords[-1])]
        excluded_road_edge_keys = set(excluded_road_edge_keys or [])

        for point in endpoints:
            refs = self._corridor_refs_near_point(
                point,
                proposals,
                None,
                road_graph,
                snap_m=snap_m,
                min_ref_len_m=min_ref_len_m,
                excluded_road_edge_keys=excluded_road_edge_keys,
            )
            if not any(float(ref.get("distance_m", float("inf"))) <= float(attach_m) for ref in refs):
                return False
        return True

    def _road_edge_is_junction_connectivity_link(
            self,
            road_entry,
            road_graph,
            excluded_road_edge_keys=None,
            junction_radius_m=15.0,
            min_branch_len_m=8.0,
            min_total_incident_branches=3,
    ):
        line = road_entry.get("line")
        if line is None or line.is_empty:
            return False
        coords = list(line.coords)
        if len(coords) < 2:
            return False

        base = tuple(coords[0])
        target = tuple(coords[-1])
        edge_key = tuple(road_entry.get("edge_key")) if road_entry.get("edge_key") is not None else canonical_edge_key(base, target)
        excluded = {
            tuple(item)
            for item in (excluded_road_edge_keys or [])
            if item is not None
        }
        excluded.add(edge_key)

        junction_like = (
                self._point_in_real_junction_neighborhood(base, road_graph, radius_m=junction_radius_m)
                or self._point_in_real_junction_neighborhood(target, road_graph, radius_m=junction_radius_m)
                or self._point_forms_real_junction_with_proposal(base, target, road_graph)
                or self._point_forms_real_junction_with_proposal(target, base, road_graph)
        )
        if not junction_like:
            return False

        def _meaningful_neighbors(point):
            point = tuple(point)
            if point not in road_graph.nodes():
                return []
            neighbors = []
            for nbr in road_graph.neighbors(point):
                nbr = tuple(nbr)
                nbr_key = canonical_edge_key(point, nbr)
                if nbr_key in excluded:
                    continue
                if self._trace_effective_branch_length(
                        point,
                        nbr,
                        road_graph,
                        target_len_m=min_branch_len_m,
                ) < float(min_branch_len_m):
                    continue
                neighbors.append(nbr)
            return neighbors

        base_neighbors = _meaningful_neighbors(base)
        target_neighbors = _meaningful_neighbors(target)
        if not base_neighbors or not target_neighbors:
            return False
        if len(base_neighbors) + len(target_neighbors) < int(min_total_incident_branches):
            return False

        graph = nx.Graph()
        for u, v in road_graph.edges():
            key = canonical_edge_key(tuple(u), tuple(v))
            if key in excluded:
                continue
            graph.add_edge(tuple(u), tuple(v))

        for left in base_neighbors:
            for right in target_neighbors:
                if left in graph.nodes() and right in graph.nodes() and nx.has_path(graph, left, right):
                    return False
        return True

    def _parallel_bridge_is_junction_internal_connection(
            self,
            base,
            target,
            base_ref,
            target_ref,
            road_graph,
            junction_radius_m=15.0,
    ):
        base_in_junction = (
                self._point_in_real_junction_neighborhood(base, road_graph, radius_m=junction_radius_m)
                or self._point_forms_real_junction_with_proposal(base, target, road_graph)
        )
        target_in_junction = (
                self._point_in_real_junction_neighborhood(target, road_graph, radius_m=junction_radius_m)
                or self._point_forms_real_junction_with_proposal(target, base, road_graph)
        )
        if not (base_in_junction and target_in_junction):
            return False

        # If either endpoint is still attached to the middle of a corridor, keep
        # the bridge suppression active; this catches junction-to-parallel-road shortcuts.
        if self._point_is_corridor_midpoint(base, base_ref, road_graph):
            return False
        if self._point_is_corridor_midpoint(target, target_ref, road_graph):
            return False
        return True

    def _point_forms_real_junction_with_proposal(
            self,
            point,
            proposal_other_endpoint,
            road_graph,
            min_effective_branches=3,
            min_branch_len_m=12.0,
            min_axis_groups=2,
            axis_group_deg=25.0,
    ):
        point = tuple(point)
        if point not in road_graph.nodes():
            return False

        branch_angles = []
        for nbr in road_graph.neighbors(point):
            branch_len = self._trace_effective_branch_length(point, nbr, road_graph, target_len_m=min_branch_len_m)
            if branch_len < float(min_branch_len_m):
                continue
            angle = self._branch_initial_axis_angle(point, nbr, road_graph)
            if angle is not None:
                branch_angles.append(float(angle))

        proposal_len = self._node_distance_m(point, proposal_other_endpoint)
        if proposal_len >= float(min_branch_len_m):
            proposal_angle = math.degrees(
                math.atan2(
                    float(proposal_other_endpoint[1]) - float(point[1]),
                    float(proposal_other_endpoint[0]) - float(point[0]),
                )
            ) % 180.0
            branch_angles.append(float(proposal_angle))

        if len(branch_angles) < int(min_effective_branches):
            return False
        return len(self._merge_axis_angle_groups(branch_angles, gap_deg=axis_group_deg)) >= int(min_axis_groups)

    def _point_in_real_junction_neighborhood(self, point, road_graph, radius_m=15.0):
        point = tuple(point)
        if point in road_graph.nodes() and self._is_real_junction_node(point, road_graph):
            return True
        for node in road_graph.nodes():
            if self._node_distance_m(point, node) > float(radius_m):
                continue
            if self._is_real_junction_node(node, road_graph):
                return True
        return False

    def _is_real_junction_node(
            self,
            node,
            road_graph,
            min_effective_branches=3,
            min_branch_len_m=12.0,
            min_axis_groups=2,
            axis_group_deg=25.0,
    ):
        node = tuple(node)
        if node not in road_graph.nodes() or road_graph.degree(node) < 3:
            return False

        branch_angles = []
        for nbr in road_graph.neighbors(node):
            branch_len = self._trace_effective_branch_length(node, nbr, road_graph, target_len_m=min_branch_len_m)
            if branch_len < float(min_branch_len_m):
                continue
            angle = self._branch_initial_axis_angle(node, nbr, road_graph)
            if angle is not None:
                branch_angles.append(float(angle))

        if len(branch_angles) < int(min_effective_branches):
            return False
        return len(self._merge_axis_angle_groups(branch_angles, gap_deg=axis_group_deg)) >= int(min_axis_groups)

    def _trace_effective_branch_length(
            self,
            node,
            nbr,
            road_graph,
            target_len_m=12.0,
            max_steps=8,
            max_turn_deg=45.0,
    ):
        prev = tuple(node)
        cur = tuple(nbr)
        total = self._graph_edge_length_m(prev, cur, road_graph)
        steps = 0

        while total < float(target_len_m) and steps < int(max_steps):
            steps += 1
            if cur not in road_graph.nodes():
                break
            next_nodes = [tuple(item) for item in road_graph.neighbors(cur) if tuple(item) != prev]
            if not next_nodes:
                break

            nxt = self._choose_straight_branch_continuation(
                prev,
                cur,
                next_nodes,
                max_turn_deg=max_turn_deg,
            )
            if nxt is None:
                break
            total += self._graph_edge_length_m(cur, nxt, road_graph)
            prev, cur = cur, nxt
        return float(total)

    def _choose_straight_branch_continuation(self, prev, cur, next_nodes, max_turn_deg=45.0):
        incoming = np.array([float(cur[0]) - float(prev[0]), float(cur[1]) - float(prev[1])], dtype=float)
        best_node = None
        best_turn = float("inf")
        for nxt in next_nodes:
            outgoing = np.array([float(nxt[0]) - float(cur[0]), float(nxt[1]) - float(cur[1])], dtype=float)
            turn = self._directed_vector_angle_diff(incoming, outgoing)
            if turn < best_turn:
                best_turn = turn
                best_node = nxt
        if best_node is None or best_turn > float(max_turn_deg):
            return None
        return best_node

    def _directed_vector_angle_diff(self, vec1, vec2):
        n1 = np.linalg.norm(vec1)
        n2 = np.linalg.norm(vec2)
        if n1 < 1e-12 or n2 < 1e-12:
            return 180.0
        cos_theta = np.dot(vec1, vec2) / (n1 * n2)
        cos_theta = max(-1.0, min(1.0, cos_theta))
        return float(np.degrees(np.arccos(cos_theta)))

    def _graph_edge_length_m(self, u, v, road_graph):
        data = road_graph.get_edge_data(u, v, default={}) or {}
        if data and all(isinstance(val, dict) for val in data.values()):
            data = next(iter(data.values()))
        line = self._edge_line_from_data(u, v, data)
        return self._line_length_m(line)

    def _branch_initial_axis_angle(self, node, nbr, road_graph):
        data = road_graph.get_edge_data(node, nbr, default={}) or {}
        if data and all(isinstance(val, dict) for val in data.values()):
            data = next(iter(data.values()))
        line = self._edge_line_from_data(node, nbr, data)
        coords = list(line.coords)
        if len(coords) < 2:
            return None
        node = tuple(node)
        if self._node_distance_m(node, coords[0]) <= self._node_distance_m(node, coords[-1]):
            p1, p2 = coords[0], coords[1]
        else:
            p1, p2 = coords[-1], coords[-2]
        angle = math.degrees(math.atan2(float(p2[1]) - float(p1[1]), float(p2[0]) - float(p1[0])))
        return angle % 180.0

    def _merge_axis_angle_groups(self, angles, gap_deg=25.0):
        groups = []
        for angle in sorted(float(a) % 180.0 for a in angles):
            matched = False
            for group in groups:
                if self._axis_angle_diff(angle, group[0]) <= float(gap_deg):
                    group.append(angle)
                    matched = True
                    break
            if not matched:
                groups.append([angle])
        if len(groups) > 1 and self._axis_angle_diff(groups[0][0], groups[-1][0]) <= float(gap_deg):
            groups[0].extend(groups.pop())
        return groups

    def _axis_angle_diff(self, a, b):
        diff = abs((float(a) % 180.0) - (float(b) % 180.0))
        return min(diff, 180.0 - diff)

    def _point_is_corridor_midpoint(
            self,
            point,
            ref,
            road_graph,
            min_ref_len_m=25.0,
            endpoint_margin_m=8.0,
            junction_radius_m=15.0,
    ):
        if not ref or ref.get("line") is None:
            return False
        if float(ref.get("length_m", 0.0)) < float(min_ref_len_m):
            return False
        if self._point_in_real_junction_neighborhood(point, road_graph, radius_m=junction_radius_m):
            return False

        coords = list(ref["line"].coords)
        if len(coords) < 2:
            return False
        start_gap = self._node_distance_m(point, coords[0])
        end_gap = self._node_distance_m(point, coords[-1])
        return start_gap > float(endpoint_margin_m) and end_gap > float(endpoint_margin_m)

    def _corridor_refs_near_point(
            self,
            point,
            proposals,
            exclude_idx,
            road_graph,
            snap_m=16.0,
            min_ref_len_m=8.0,
            corridor_trace_m=40.0,
            corridor_local_turn_deg=30.0,
            corridor_axis_drift_deg=25.0,
            excluded_road_edge_keys=None,
            exclude_source_group=None,
            exclude_optimized_roads=False,
    ):
        refs = []
        point = tuple(point)
        excluded_road_edge_keys = {
            tuple(edge_key)
            for edge_key in (excluded_road_edge_keys or [])
            if edge_key is not None
        }

        for u, v, data in road_graph.edges(data=True):
            edge_key = tuple(sorted((tuple(u), tuple(v))))
            if edge_key in excluded_road_edge_keys:
                continue
            if exclude_optimized_roads and not self._road_entry_is_independent_existing_support(data):
                continue
            line = self._edge_line_from_data(u, v, data)
            if line is None or line.is_empty:
                continue
            dist_m = self._point_line_distance_m(point, line)
            if dist_m > float(snap_m):
                continue
            traced_line, traced_edges = self._trace_corridor_ref_line(
                u,
                v,
                road_graph,
                max_total_len_m=corridor_trace_m,
                max_local_turn_deg=corridor_local_turn_deg,
                max_axis_drift_deg=corridor_axis_drift_deg,
            )
            if traced_line is None or traced_line.is_empty:
                traced_line = line
                traced_edges = {edge_key}
            if excluded_road_edge_keys and set(traced_edges).intersection(excluded_road_edge_keys):
                continue
            if exclude_optimized_roads:
                traced_has_generated_edge = False
                for traced_key in traced_edges:
                    if traced_key is None or len(traced_key) != 2:
                        continue
                    edge_data = road_graph.get_edge_data(tuple(traced_key[0]), tuple(traced_key[1]), default={})
                    if not self._road_entry_is_independent_existing_support(edge_data):
                        traced_has_generated_edge = True
                        break
                if traced_has_generated_edge:
                    continue
            length_m = self._line_length_m(traced_line)
            if length_m < float(min_ref_len_m):
                continue
            dist_m = self._point_line_distance_m(point, traced_line)
            if dist_m > float(snap_m):
                continue
            refs.append({
                "source": "road",
                "edge_key": edge_key,
                "traced_edge_keys": sorted(traced_edges),
                "line": traced_line,
                "distance_m": float(dist_m),
                "length_m": float(length_m),
                "type": data.get("type"),
                "id": data.get("id"),
            })

        for idx, candidate in enumerate(proposals):
            if idx == exclude_idx:
                continue
            source_group = self._proposal_source_group(candidate)
            if exclude_source_group is not None and source_group == exclude_source_group:
                continue
            line = self._proposal_line(candidate)
            if line is None or line.is_empty:
                continue
            length_m = self._line_length_m(line)
            if length_m < float(min_ref_len_m):
                continue
            dist_m = self._point_line_distance_m(point, line)
            if dist_m > float(snap_m):
                continue
            refs.append({
                "source": "proposal",
                "proposal_idx": int(idx),
                "source_group": source_group,
                "line": line,
                "distance_m": float(dist_m),
                "length_m": float(length_m),
            })

        refs.sort(key=lambda item: (item["distance_m"], -item["length_m"]))
        return refs

    def _trace_corridor_ref_line(
            self,
            u,
            v,
            road_graph,
            max_total_len_m=40.0,
            max_local_turn_deg=30.0,
            max_axis_drift_deg=25.0,
            max_steps=12,
    ):
        u = tuple(u)
        v = tuple(v)
        if u not in road_graph.nodes() or v not in road_graph.nodes():
            return None, set()

        ref_lat = float((u[1] + v[1]) * 0.5)
        initial_vec = self._coord_vector_m(u, v, ref_lat=ref_lat)
        if np.linalg.norm(initial_vec) < 1e-9:
            return None, set()

        side_len_m = max(float(max_total_len_m) * 0.5, self._node_distance_m(u, v))
        left_nodes, left_edges = self._trace_corridor_side_nodes(
            prev=v,
            cur=u,
            anchor=v,
            initial_axis_vec=initial_vec,
            road_graph=road_graph,
            max_len_m=side_len_m,
            max_local_turn_deg=max_local_turn_deg,
            max_axis_drift_deg=max_axis_drift_deg,
            max_steps=max_steps,
        )
        right_nodes, right_edges = self._trace_corridor_side_nodes(
            prev=u,
            cur=v,
            anchor=u,
            initial_axis_vec=initial_vec,
            road_graph=road_graph,
            max_len_m=side_len_m,
            max_local_turn_deg=max_local_turn_deg,
            max_axis_drift_deg=max_axis_drift_deg,
            max_steps=max_steps,
        )

        path_nodes = list(reversed(left_nodes)) + [v] + right_nodes[1:]
        if len(path_nodes) < 2:
            path_nodes = [u, v]
        line = self._line_from_graph_node_path(path_nodes, road_graph)
        traced_edges = set(left_edges)
        traced_edges.update(right_edges)
        traced_edges.add(canonical_edge_key(u, v))
        return line, traced_edges

    def _trace_corridor_side_nodes(
            self,
            prev,
            cur,
            anchor,
            initial_axis_vec,
            road_graph,
            max_len_m,
            max_local_turn_deg,
            max_axis_drift_deg,
            max_steps,
    ):
        prev = tuple(prev)
        cur = tuple(cur)
        anchor = tuple(anchor)
        nodes = [cur]
        edges = {canonical_edge_key(prev, cur)}
        total = 0.0
        steps = 0

        while total < float(max_len_m) and steps < int(max_steps):
            steps += 1
            if cur not in road_graph.nodes():
                break
            next_nodes = [tuple(item) for item in road_graph.neighbors(cur) if tuple(item) != prev]
            if not next_nodes:
                break

            nxt = self._choose_corridor_trace_continuation(
                prev,
                cur,
                anchor,
                next_nodes,
                initial_axis_vec,
                max_local_turn_deg=max_local_turn_deg,
                max_axis_drift_deg=max_axis_drift_deg,
            )
            if nxt is None:
                break

            edge_len = self._graph_edge_length_m(cur, nxt, road_graph)
            if edge_len <= 0.0:
                break
            total += edge_len
            edges.add(canonical_edge_key(cur, nxt))
            nodes.append(nxt)
            prev, cur = cur, nxt

        return nodes, edges

    def _choose_corridor_trace_continuation(
            self,
            prev,
            cur,
            anchor,
            next_nodes,
            initial_axis_vec,
            max_local_turn_deg=30.0,
            max_axis_drift_deg=25.0,
    ):
        ref_lat = float((prev[1] + cur[1]) * 0.5)
        incoming = self._coord_vector_m(prev, cur, ref_lat=ref_lat)
        best_node = None
        best_turn = float("inf")

        for nxt in next_nodes:
            nxt = tuple(nxt)
            local_ref_lat = float((cur[1] + nxt[1]) * 0.5)
            outgoing = self._coord_vector_m(cur, nxt, ref_lat=local_ref_lat)
            local_turn = self._directed_vector_angle_diff(incoming, outgoing)
            if local_turn > float(max_local_turn_deg):
                continue

            axis_ref_lat = float((anchor[1] + nxt[1]) * 0.5)
            overall_axis = self._coord_vector_m(anchor, nxt, ref_lat=axis_ref_lat)
            axis_drift = self._vector_angle_diff(initial_axis_vec, overall_axis)
            if axis_drift > float(max_axis_drift_deg):
                continue

            if local_turn < best_turn:
                best_turn = local_turn
                best_node = nxt
        return best_node

    def _line_from_graph_node_path(self, path_nodes, road_graph):
        coords = []
        for idx, (u, v) in enumerate(zip(path_nodes[:-1], path_nodes[1:])):
            data = road_graph.get_edge_data(u, v, default={}) or {}
            if data and all(isinstance(val, dict) for val in data.values()):
                data = next(iter(data.values()))
            line = self._edge_line_from_data(u, v, data)
            if line is None or line.is_empty:
                edge_coords = [tuple(u), tuple(v)]
            else:
                edge_coords = list(line.coords)
                if self._node_distance_m(u, edge_coords[-1]) < self._node_distance_m(u, edge_coords[0]):
                    edge_coords = list(reversed(edge_coords))
            if idx == 0:
                coords.extend(edge_coords)
            else:
                coords.extend(edge_coords[1:])
        if len(coords) < 2:
            coords = list(path_nodes[:2])
        return LineString(coords)

    def _edge_line_from_data(self, u, v, data):
        coords = data.get("coords")
        if coords and len(coords) >= 2:
            return LineString([(pt.lng, pt.lat) for pt in coords])
        geom = data.get("geometry")
        if geom is not None and not geom.is_empty:
            if geom.geom_type == "LineString":
                return geom
            if geom.geom_type == "MultiLineString":
                geoms = list(geom.geoms)
                if geoms:
                    return max(geoms, key=lambda g: getattr(g, "length", 0.0))
        return LineString([u, v])

    def _line_length_m(self, line):
        coords = list(line.coords)
        if len(coords) < 2:
            return 0.0
        total = 0.0
        for p1, p2 in zip(coords[:-1], coords[1:]):
            total += haversine_distance(p1[0], p1[1], p2[0], p2[1])
        return total

    def _point_line_distance_m(self, point, line):
        ref_lat = float(point[1])
        point_xy = self._to_local_xy([point], ref_lat=ref_lat)
        line_xy = self._to_local_xy(list(line.coords), ref_lat=ref_lat)
        return float(Point(point_xy[0]).distance(LineString(line_xy)))

    def _line_lateral_gap_m(self, line1, line2):
        ref_lat = float((line1.centroid.y + line2.centroid.y) * 0.5)
        line1_xy = LineString(self._to_local_xy(list(line1.coords), ref_lat=ref_lat))
        line2_xy = LineString(self._to_local_xy(list(line2.coords), ref_lat=ref_lat))
        return float(line1_xy.distance(line2_xy))

    def _to_local_xy(self, coords, ref_lat):
        cos_lat = max(abs(np.cos(np.radians(ref_lat))), 1e-6)
        return [(float(x) * 111320.0 * cos_lat, float(y) * 111320.0) for x, y in coords]

    def _coord_vector_m(self, p1, p2, ref_lat=None):
        if ref_lat is None:
            ref_lat = float((p1[1] + p2[1]) * 0.5)
        xy1, xy2 = self._to_local_xy([p1, p2], ref_lat=ref_lat)
        return np.array([xy2[0] - xy1[0], xy2[1] - xy1[1]], dtype=float)

    def _node_distance_m(self, p1, p2):
        return haversine_distance(p1[0], p1[1], p2[0], p2[1])

    def _local_direction_from_base(self, base_node, road_graph):
        if base_node not in road_graph.nodes():
            return None
        neighbors = list(road_graph.neighbors(base_node))
        if not neighbors:
            return None
        parent = neighbors[0]
        return np.array([base_node[0] - parent[0], base_node[1] - parent[1]])

    def _local_direction_near_target(self, target_node, road_graph):
        target_pt = Point(target_node)
        best_vec = None
        best_dist = float("inf")
        for _, _, data in road_graph.edges(data=True):
            coords = data.get("coords")
            if not coords or len(coords) < 2:
                continue
            line_coords = [(pt.lng, pt.lat) for pt in coords]
            line = LineString(line_coords)
            dist = line.distance(target_pt)
            if dist < best_dist:
                best_dist = dist
                nearest_index = 0
                nearest_dist = float("inf")
                for idx in range(len(line_coords) - 1):
                    seg = LineString([line_coords[idx], line_coords[idx + 1]])
                    seg_dist = seg.distance(target_pt)
                    if seg_dist < nearest_dist:
                        nearest_dist = seg_dist
                        nearest_index = idx
                p1 = line_coords[nearest_index]
                p2 = line_coords[nearest_index + 1]
                best_vec = np.array([p2[0] - p1[0], p2[1] - p1[1]])
        return best_vec

    def _vector_angle_diff(self, vec1, vec2):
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

    def _line_angle_difference(self, line1, line2):
        c1 = list(line1.coords)
        c2 = list(line2.coords)
        vec1 = np.array([c1[-1][0] - c1[0][0], c1[-1][1] - c1[0][1]])
        vec2 = np.array([c2[-1][0] - c2[0][0], c2[-1][1] - c2[0][1]])
        return self._vector_angle_diff(vec1, vec2)

    def _shoelace_area(self, pts):
        area = 0.0
        for idx in range(len(pts)):
            x1, y1 = pts[idx]
            x2, y2 = pts[(idx + 1) % len(pts)]
            area += x1 * y2 - x2 * y1
        return 0.5 * area


class ConnectSegment:
    def __init__(self, env):
        self.env = env

    @prompts(
        name="Connect Road Segments",
        description=(
                "批量执行道路连接操作。"
                "此工具会自动从配置文件读取 'connection_tasks'，将所有待定的断头路进行物理连接。"
                "连接完成后会自动保存修改后的地图。"
                "不需要输入参数 (Action Input: 'None')。"
        )
    )
    def inference(self, input_str) -> str:
        try:
            # Expected input is a config key and an optional output path separated by |.
            parts = str(input_str).split('|')
            config_key = parts[0].strip()
            exp_out_dir = load_from_config("EXP_OUTPUT_DIR", "./topomap_environment/output")
            default_out = os.path.join(exp_out_dir, "04_final_maps", "map_connected.shp")
            output_path = parts[1].strip() if len(parts) > 1 else default_out

            connect_list = load_from_config(config_key, [])
            if not connect_list:
                return json.dumps({
                    "status": "skipped",
                    "message": "配置文件中没有找到待连接的任务 (connection_tasks 为空)。"
                }, ensure_ascii=False)

            success_count = 0
            fail_count = 0
            details = []
            original_task_count = len(connect_list)

            pending_tasks = list(enumerate(connect_list))
            last_errors = {}
            max_passes = max(1, len(pending_tasks) + 1)
            for _pass_idx in range(max_passes):
                if not pending_tasks:
                    break
                next_pending = []
                made_progress = False
                for task_idx, task in pending_tasks:
                    base_node = tuple(task["base_node"])
                    target_coords = task["target_node"]
                    target_coords_tuple = tuple(target_coords)
                    base_type = str(task.get("base_type", "")).strip()
                    allow_off_graph_base = base_type == "trajectory_seed_point"
                    use_target_segment_hint = base_type in {"trajectory_seed_point", "trajectory_seed_line_endpoint"}
                    base_env = getattr(self.env, "env", None)
                    vector_snapshot = None
                    if base_env is not None and getattr(base_env, "vector_map", None) is not None:
                        vector_snapshot = base_env.vector_map.copy(deep=True)
                    try:
                        target_segment_info = {}
                        if use_target_segment_hint:
                            target_segment_info = (
                                task.get("target_segment_info")
                                or task.get("virtual_link_info")
                                or {}
                            )
                        result_msg = self.env.execute_single_connection(
                            base_node,
                            target_coords_tuple,
                            allow_off_graph_base=allow_off_graph_base,
                            target_segment_info=target_segment_info,
                            use_target_segment_hint=use_target_segment_hint,
                        )
                        success_count += 1
                        made_progress = True
                        details.append(f"Connected {base_node} -> {target_coords}: {result_msg}")
                        last_errors.pop(task_idx, None)
                    except Exception as e:
                        if vector_snapshot is not None:
                            base_env.vector_map = vector_snapshot
                            if hasattr(base_env, "_build_topology_graph"):
                                base_env.road_graph = base_env._build_topology_graph(base_env.vector_map)
                        last_errors[task_idx] = str(e)
                        next_pending.append((task_idx, task))
                if not next_pending:
                    pending_tasks = []
                    break
                if not made_progress:
                    pending_tasks = next_pending
                    break
                pending_tasks = next_pending

            if pending_tasks:
                fail_count = len(pending_tasks)
                for task_idx, task in pending_tasks:
                    base_node = tuple(task.get("base_node", []))
                    details.append(f"Failed {base_node}: {last_errors.get(task_idx, 'unknown error')}")

            if hasattr(self.env, "save_map"):
                self.env.save_map(output_path)

            if fail_count > 0:
                print(
                    f"[ConnectSegment] WARNING: {fail_count}/{original_task_count} connection task(s) failed. "
                    "Failed tasks were rolled back before saving."
                )
                for detail in details:
                    if str(detail).startswith("Failed "):
                        print(f"[ConnectSegment] {detail}")

            return json.dumps({
                "status": "completed",
                "summary": {
                    "total_tasks": original_task_count,
                    "success": success_count,
                    "failed": fail_count,
                    "output_path": output_path
                },
                "details": details,
                "explanation": {
                    "action": "所有连接任务已处理并保存。",
                    "next_step": "The saved map can be opened in a GIS viewer.",
                }
            }, ensure_ascii=False, indent=2)

        except Exception as e:
            return json.dumps({"error": f"Connection process failed: {str(e)}"}, ensure_ascii=False)


class GenerateFlowVirtualCandidates:
    def __init__(self, env):
        self.env = env
        self.link_generator = LinkGenerator(radius=100.0)

    @prompts(
        name="Generate Flow Virtual Candidates",
        description=(
            "Generate synthetic connection candidates from dominant trajectory flow for one base node. "
            "Input format: 'lon,lat'. Example: '108.954815,34.229280'."
        )
    )
    def inference(self, base_node_str: str) -> str:
        try:
            if not is_traj_flow_enabled():
                return json.dumps({
                    "status": "skipped",
                    "reason": "Flow-virtual generation is disabled because TRAJ_USAGE_MODE is not flow."
                }, ensure_ascii=False)
            if not is_flow_virtual_candidate_enabled():
                return json.dumps({
                    "status": "skipped",
                    "reason": "Flow-virtual generation is disabled because ENABLE_FLOW_VIRTUAL_CANDIDATE=false."
                }, ensure_ascii=False)

            if not base_node_str or str(base_node_str).strip().lower() in {"none", "null"}:
                return json.dumps({
                    "error": "Missing base node. Please provide 'lon,lat'."
                }, ensure_ascii=False)

            nums = re.findall(r"[-+]?\d*\.\d+|[-+]?\d+", str(base_node_str))
            if len(nums) < 2:
                return json.dumps({
                    "error": "Invalid input format. Expected 'lon,lat'."
                }, ensure_ascii=False)

            base_node = (float(nums[0]), float(nums[1]))
            road_graph = self.env.get_road_graph()
            if road_graph is None:
                return json.dumps({"error": "road_graph is not initialized."}, ensure_ascii=False)
            if base_node not in road_graph.nodes():
                return json.dumps({
                    "error": f"Base node {base_node} not found in current road graph."
                }, ensure_ascii=False)

            flow_payload = self.env.get_dominant_flow_features(base_node, return_debug=True)
            if not isinstance(flow_payload, dict):
                return json.dumps({
                    "status": "skipped",
                    "reason": "No flow payload available for this node.",
                    "base_node": [base_node[0], base_node[1]]
                }, ensure_ascii=False)

            flow_meta = flow_payload.get("flow_meta", {}) or {}
            allow_flow_virtual = bool(flow_meta.get("allow_flow_virtual", False))
            if not allow_flow_virtual:
                return json.dumps({
                    "status": "skipped",
                    "reason": "Flow-virtual disabled by reliability gate.",
                    "base_node": [base_node[0], base_node[1]],
                    "flow_meta": flow_meta
                }, ensure_ascii=False)

            dominant_flows = flow_payload.get("dominant_flows", [])
            flow_vectors = flow_payload.get("flow_vectors", [])

            neighbors = list(road_graph.neighbors(base_node))
            incoming_vec = None
            if neighbors:
                f_node = neighbors[0]
                incoming_vec = (f_node[0] - base_node[0], f_node[1] - base_node[1])

            virtual_links = self.env.get_virtual_links_for_base_node(base_node, road_graph, self.link_generator)
            existing_candidates = self.env.convert_virtual_links_to_candidates(base_node, virtual_links, road_graph)

            synth_result = self.env.synthesize_flow_virtual_candidates(
                base_node=base_node,
                dominant_flows=dominant_flows,
                flow_vectors=flow_vectors,
                road_graph=road_graph,
                existing_candidates=existing_candidates,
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

            candidates = synth_result.get("candidates", [])
            summary = synth_result.get("summary", {})
            save_to_config("LAST_FLOW_VIRTUAL_CANDIDATES", {
                "base_node": [base_node[0], base_node[1]],
                "flow_meta": flow_meta,
                "summary": summary,
                "candidates": _compact_virtual_candidates_for_config(candidates)
            })

            return json.dumps({
                "status": "success",
                "base_node": [base_node[0], base_node[1]],
                "generated_count": len(candidates),
                "summary": summary,
                "flow_meta": flow_meta,
                "candidates": candidates
            }, ensure_ascii=False)
        except Exception as e:
            traceback.print_exc()
            return json.dumps({"error": str(e)}, ensure_ascii=False)


class CleanMicroStructures:
    def __init__(self, env):
        self.env = env

    @prompts(
        name="Clean Micro Structures",
        description=(
            "Clean tiny abnormal loops/zigzags before candidate generation. "
            "Input can be 'edge_len' or 'edge_len,cycle_area,hard_cycle_area'. "
            "Example: '5' or '5,600,6'."
        )
    )
    def inference(self, input_str: str) -> str:
        try:
            nums = re.findall(r"[-+]?\d*\.\d+|[-+]?\d+", str(input_str or ""))
            micro_edge_len_m = float(nums[0]) if len(nums) >= 1 else 5.0
            micro_cycle_area_m2 = float(nums[1]) if len(nums) >= 2 else 600.0
            hard_cycle_area_m2 = float(nums[2]) if len(nums) >= 3 else 6.0

            result = self.env.clean_micro_structures(
                micro_edge_len_m=micro_edge_len_m,
                micro_cycle_area_m2=micro_cycle_area_m2,
                hard_cycle_area_m2=hard_cycle_area_m2
            )

            return json.dumps({
                "status": "success",
                "candidate_cycle_count": result.get("candidate_cycle_count", 0),
                "cycle_iterations_run": result.get("cycle_iterations_run", 0),
                "pruned_cycle_count": result.get("pruned_cycle_count", 0),
                "pruned_cycle_edge_count": result.get("pruned_cycle_edge_count", 0),
                "simplified_row_count": result.get("simplified_row_count", 0),
                "removed_zigzag_vertex_count": result.get("removed_zigzag_vertex_count", 0),
                "removed_row_count": result.get("removed_row_count", 0),
                "micro_edge_len_m": result.get("micro_edge_len_m", micro_edge_len_m),
                "micro_cycle_area_m2": result.get("micro_cycle_area_m2", micro_cycle_area_m2),
                "hard_cycle_area_m2": result.get("hard_cycle_area_m2", hard_cycle_area_m2),
                "records": result.get("records", []),
                "vis_records": result.get("vis_records", {}),
                "note": result.get("note", "Micro structures cleaned.")
            }, ensure_ascii=False)
        except Exception as e:
            traceback.print_exc()
            return json.dumps({"error": str(e)}, ensure_ascii=False)


class PruneSidecarFragments:
    def __init__(self, env):
        self.env = env

    @prompts(
        name="Prune Sidecar Fragments",
        description=(
            "Prune short isolated sidecar-like fragments parallel to major roads. "
            "Input: max component length in meters, e.g. '55'."
        )
    )
    def inference(self, threshold_str: str) -> str:
        try:
            nums = re.findall(r"[-+]?\d*\.\d+|[-+]?\d+", str(threshold_str or ""))
            max_len = float(nums[0]) if nums else 55.0

            result = self.env.prune_sidecar_fragments(max_component_length=max_len)
            save_to_config("PRUNED_SIDECAR_RECORDS", result.get("pruned_records", []))

            return json.dumps({
                "status": "success",
                "candidate_count": result.get("candidate_count", 0),
                "pruned_component_count": result.get("pruned_component_count", 0),
                "pruned_edge_count": result.get("pruned_edge_count", 0),
                "max_component_length": max_len,
                "note": "Parallel sidecar-like isolated fragments near major roads were pruned."
            }, ensure_ascii=False)
        except Exception as e:
            traceback.print_exc()
            return json.dumps({"error": str(e)}, ensure_ascii=False)


class CleanIsolatedFragments:
    def __init__(self, env):
        self.env = env

    @prompts(name="Clean Isolated Fragments",
             description="清理地图中孤立的短小路段（噪声）。输入为长度阈值（米），例如 '50'。不填默认为 50 米。")
    def inference(self, threshold_str: str) -> str:
        try:
            if threshold_str and str(threshold_str) != "None":
                nums = re.findall(r"[-+]?\d*\.\d+|[-+]?\d+", str(threshold_str))
                threshold = float(nums[0]) if nums else 25.0
            else:
                threshold = 25.0

            print(f"[Clean] Removing isolated segments shorter than {threshold} m.")

            result = self.env.clean_map_noise(threshold)

            return json.dumps({
                "status": "success",
                "removed_islands_count": result["removed_islands_count"],
                "removed_spurs_count": result["removed_spurs_count"],
                "threshold_used": threshold,
                "note": "Map has been updated. Isolated noise removed."
            }, ensure_ascii=False)

        except Exception as e:
            traceback.print_exc()
            return json.dumps({"error": str(e)}, ensure_ascii=False)


class RelocateMisalignedFragments:
    def __init__(self, env):
        self.env = env

    @prompts(
        name="Relocate Misaligned Fragments",
        description=(
            "纠正短小、孤立、但与周围主路平行的错位碎段。"
            "输入为最大候选碎段长度（米），例如 '45'。不填默认为 45 米。"
        )
    )
    def inference(self, threshold_str: str) -> str:
        try:
            if threshold_str and str(threshold_str) != "None":
                nums = re.findall(r"[-+]?\d*\.\d+|[-+]?\d+", str(threshold_str))
                max_len = float(nums[0]) if nums else 45.0
            else:
                max_len = 45.0

            print(f"[Relocate] Maximum fragment length is {max_len} m.")
            result = self.env.relocate_misaligned_fragments(max_component_length=max_len)
            save_to_config("RELOCATED_FRAGMENT_RECORDS", result.get("relocated_records", []))
            save_to_config("UNRESOLVED_FRAGMENT_RECORDS", result.get("unresolved_records", []))
            return json.dumps({
                "status": "success",
                "relocated_count": result["relocated_count"],
                "candidate_count": result["candidate_count"],
                "skipped_ambiguous_count": result["skipped_ambiguous_count"],
                "skipped_no_match_count": result["skipped_no_match_count"],
                "max_component_length": max_len,
                "note": "Misaligned short fragments have been relocated when a confident target corridor was found."
            }, ensure_ascii=False)
        except Exception as e:
            traceback.print_exc()
            return json.dumps({"error": str(e)}, ensure_ascii=False)


class SaveMap:
    def __init__(self, env):
        self.env = env
        output_dir = load_from_config("EXP_OUTPUT_DIR", "./topomap_environment/output")
        self.default_path = os.path.join(output_dir, "04_final_maps", "map_snapshot.shp")

    @prompts(name="Save Map to File",
             description="将当前地图保存为文件。输入为目标路径（例如 './output.shp'）；如果输入为 'None' 或为空，将保存到默认路径。")
    def inference(self, path: str) -> str:
        final_path = self.default_path

        if path and isinstance(path, str):
            clean_input = path.strip()
            if clean_input and clean_input.lower() != "none" and clean_input.lower() != "default":
                final_path = clean_input

        try:
            result = self.env.save_map(final_path)

            if result:
                return str(result)
            return f"Map successfully saved to {final_path}"

        except Exception as e:
            return f"Error saving map to {final_path}: {str(e)}"



