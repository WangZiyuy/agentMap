import math
from typing import Callable, Dict, Iterable, List, Tuple, Any

import numpy as np


Coord = Tuple[float, float]
EdgeKey = Tuple[Coord, Coord]


def _coord(node) -> Coord:
    return (float(node[0]), float(node[1]))


def canonical_edge_key(u, v) -> EdgeKey:
    a = _coord(u)
    b = _coord(v)
    return tuple(sorted((a, b)))


def point_distance_m(p1, p2) -> float:
    p1 = _coord(p1)
    p2 = _coord(p2)
    lat_ref = math.radians((p1[1] + p2[1]) * 0.5)
    dx = (p2[0] - p1[0]) * 111320.0 * math.cos(lat_ref)
    dy = (p2[1] - p1[1]) * 111320.0
    return math.sqrt(dx * dx + dy * dy)


def node_vector(u, v) -> np.ndarray:
    u = _coord(u)
    v = _coord(v)
    lat_ref = (u[1] + v[1]) * 0.5
    cos_lat = max(abs(math.cos(math.radians(lat_ref))), 1e-6)
    return np.array(
        [
            (v[0] - u[0]) * cos_lat,
            v[1] - u[1],
        ],
        dtype=float,
    )


def axial_angle_diff(vec1, vec2) -> float:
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
    return float(angle_deg)


def directed_angle_diff(vec1, vec2) -> float:
    if vec1 is None or vec2 is None:
        return 180.0
    n1 = np.linalg.norm(vec1)
    n2 = np.linalg.norm(vec2)
    if n1 < 1e-12 or n2 < 1e-12:
        return 180.0
    cos_theta = np.dot(vec1, vec2) / (n1 * n2)
    cos_theta = max(-1.0, min(1.0, cos_theta))
    return float(np.degrees(np.arccos(cos_theta)))


def _external_neighbors(
        node: Coord,
        cycle_set: set,
        external_neighbors_fn: Callable[[Coord, set], Iterable[Coord]],
) -> List[Coord]:
    try:
        neighbors = external_neighbors_fn(node, cycle_set) or []
    except TypeError:
        neighbors = external_neighbors_fn(node) or []
    return [_coord(nb) for nb in neighbors if _coord(nb) not in cycle_set]


def _external_neighbor_count(node, cycle_set, external_neighbors_fn) -> int:
    return len(_external_neighbors(node, cycle_set, external_neighbors_fn))


def _best_outside_alignment(node, path_neighbor, cycle_set, external_neighbors_fn) -> float:
    path_vec = node_vector(node, path_neighbor)
    if np.linalg.norm(path_vec) < 1e-12:
        return 180.0
    best = 180.0
    for nb in _external_neighbors(node, cycle_set, external_neighbors_fn):
        out_vec = node_vector(node, nb)
        if np.linalg.norm(out_vec) < 1e-12:
            continue
        best = min(best, axial_angle_diff(path_vec, out_vec))
    return float(best)


def _trace_extension_vector(
        node,
        first_neighbor,
        cycle_set,
        external_neighbors_fn,
        max_depth: int = 3,
        max_length_m: float = 40.0,
        turn_threshold_deg: float = 30.0,
) -> np.ndarray:
    origin = _coord(node)
    prev = origin
    current = _coord(first_neighbor)
    visited = {origin, current}
    total_length = point_distance_m(origin, current)

    for _ in range(max(0, max_depth - 1)):
        if total_length >= max_length_m:
            break
        incoming_vec = node_vector(prev, current)
        if np.linalg.norm(incoming_vec) < 1e-12:
            break

        candidates = []
        for nb in _external_neighbors(current, cycle_set, external_neighbors_fn):
            nb = _coord(nb)
            if nb in visited:
                continue
            out_vec = node_vector(current, nb)
            if np.linalg.norm(out_vec) < 1e-12:
                continue
            turn_deg = directed_angle_diff(incoming_vec, out_vec)
            if turn_deg <= turn_threshold_deg:
                candidates.append((turn_deg, -point_distance_m(current, nb), nb))
        if not candidates:
            break

        _, neg_len, next_node = sorted(candidates)[0]
        total_length += -neg_len
        prev = current
        current = next_node
        visited.add(current)

    return node_vector(origin, current)


def _best_extension_alignment(
        node,
        path_neighbor,
        cycle_adj,
        cycle_set,
        external_neighbors_fn,
) -> float:
    incoming_vec = node_vector(path_neighbor, node)
    if np.linalg.norm(incoming_vec) < 1e-12:
        return 180.0
    best = 180.0
    node = _coord(node)
    path_neighbor = _coord(path_neighbor)
    for nb in _external_neighbors(node, cycle_set, external_neighbors_fn):
        out_vec = _trace_extension_vector(
            node,
            nb,
            cycle_set,
            external_neighbors_fn,
        )
        if np.linalg.norm(out_vec) < 1e-12:
            continue
        best = min(best, directed_angle_diff(incoming_vec, out_vec))
    for nb in cycle_adj.get(node, set()):
        nb = _coord(nb)
        if nb == path_neighbor:
            continue
        cont_vec = node_vector(node, nb)
        if np.linalg.norm(cont_vec) < 1e-12:
            continue
        best = min(best, directed_angle_diff(incoming_vec, cont_vec))
    return float(best)


def _path_nodes_on_cycle(cycle_nodes: List[Coord], idx_start: int, idx_end: int) -> List[Coord]:
    nodes = [cycle_nodes[idx_start]]
    i = idx_start
    while i != idx_end:
        i = (i + 1) % len(cycle_nodes)
        nodes.append(cycle_nodes[i])
    return nodes


def _path_edges_from_nodes(path_nodes: List[Coord], edge_map: Dict[EdgeKey, Dict[str, Any]]):
    out = []
    for i in range(len(path_nodes) - 1):
        info = edge_map.get(canonical_edge_key(path_nodes[i], path_nodes[i + 1]))
        if info is None:
            return []
        out.append(info)
    return out


def _cycle_neighbors(cycle_nodes: List[Coord], node: Coord) -> Tuple[Coord, Coord]:
    idx = cycle_nodes.index(_coord(node))
    return (
        cycle_nodes[(idx - 1) % len(cycle_nodes)],
        cycle_nodes[(idx + 1) % len(cycle_nodes)],
    )


def _path_score(path_nodes, path_edges, cycle_set, external_neighbors_fn) -> float:
    if len(path_nodes) < 2 or not path_edges:
        return -1e9
    path_len = float(sum(e.get("length_m", point_distance_m(e["u"], e["v"])) for e in path_edges))
    chord = point_distance_m(path_nodes[0], path_nodes[-1])
    straightness = min(1.0, chord / max(path_len, 1e-6))

    a0 = _best_outside_alignment(path_nodes[0], path_nodes[1], cycle_set, external_neighbors_fn)
    a1 = _best_outside_alignment(path_nodes[-1], path_nodes[-2], cycle_set, external_neighbors_fn)
    align0 = max(0.0, (35.0 - a0) / 35.0)
    align1 = max(0.0, (35.0 - a1) / 35.0)
    ext0 = _external_neighbor_count(path_nodes[0], cycle_set, external_neighbors_fn)
    ext1 = _external_neighbor_count(path_nodes[-1], cycle_set, external_neighbors_fn)

    return float(2.2 * (align0 + align1) + 1.1 * straightness + 0.15 * (ext0 + ext1))


def select_cycle_anchor_paths(
        cycle_nodes: List[Coord],
        edge_infos: List[Dict[str, Any]],
        external_neighbors_fn: Callable[[Coord, set], Iterable[Coord]],
) -> Dict[str, Any]:
    """
    Resolve a small cycle by comparing continuity to roads/proposals outside the cycle.

    Returns a strategy plus edge keys to keep/drop. This intentionally works on
    generic edge dictionaries so preprocessing and cluster-level consolidation can
    share the same topology decision logic.
    """
    cycle_nodes = [_coord(n) for n in cycle_nodes]
    if len(cycle_nodes) >= 2 and cycle_nodes[0] == cycle_nodes[-1]:
        cycle_nodes = cycle_nodes[:-1]
    edge_map = {}
    for edge in edge_infos:
        u = _coord(edge["u"])
        v = _coord(edge["v"])
        item = dict(edge)
        item["u"] = u
        item["v"] = v
        item["edge_key"] = item.get("edge_key") or canonical_edge_key(u, v)
        item["length_m"] = float(item.get("length_m", point_distance_m(u, v)))
        edge_map[canonical_edge_key(u, v)] = item

    cycle_set = set(cycle_nodes)
    anchors = [
        n for n in cycle_nodes
        if _external_neighbor_count(n, cycle_set, external_neighbors_fn) > 0
    ]
    all_edge_keys = {canonical_edge_key(e["u"], e["v"]) for e in edge_map.values()}
    cycle_adj = {n: set() for n in cycle_nodes}
    for edge in edge_map.values():
        u = _coord(edge["u"])
        v = _coord(edge["v"])
        if u in cycle_set and v in cycle_set:
            cycle_adj.setdefault(u, set()).add(v)
            cycle_adj.setdefault(v, set()).add(u)
    result = {
        "strategy": "skip",
        "anchor_count": len(anchors),
        "anchors": anchors,
        "keep_edge_keys": set(),
        "drop_edge_keys": set(),
        "path_scores": {},
    }

    max_support = -1
    support_by_key = {}
    # Endpoint continuation is stricter than generic axial parallelism: the path
    # must keep moving forward through the endpoint, not reverse back along it.
    extension_alignment_threshold_deg = 15.0
    for edge in edge_map.values():
        u = _coord(edge["u"])
        v = _coord(edge["v"])
        support = 0
        if (
                _best_extension_alignment(u, v, cycle_adj, cycle_set, external_neighbors_fn)
                <= extension_alignment_threshold_deg
        ):
            support += 1
        if (
                _best_extension_alignment(v, u, cycle_adj, cycle_set, external_neighbors_fn)
                <= extension_alignment_threshold_deg
        ):
            support += 1
        key = canonical_edge_key(u, v)
        support_by_key[key] = support
        max_support = max(max_support, support)

    result["edge_support"] = {
        str([list(k[0]), list(k[1])]): int(v)
        for k, v in support_by_key.items()
    }
    if support_by_key and all(v > 0 for v in support_by_key.values()):
        result["strategy"] = "multi_anchor_keep_all_supported"
        result["keep_edge_keys"] = set(all_edge_keys)
        result["drop_edge_keys"] = set()
        return result

    if len(anchors) <= 1:
        if len(anchors) == 1:
            anchor = anchors[0]
            prev_node, next_node = _cycle_neighbors(cycle_nodes, anchor)
            aligned_candidates = []
            for path_neighbor in (prev_node, next_node):
                key = canonical_edge_key(anchor, path_neighbor)
                edge = edge_map.get(key)
                if edge is None:
                    continue
                align_deg = _best_outside_alignment(
                    anchor,
                    path_neighbor,
                    cycle_set,
                    external_neighbors_fn,
                )
                aligned_candidates.append({
                    "edge_key": key,
                    "neighbor": path_neighbor,
                    "alignment_deg": float(align_deg),
                    "length_m": float(edge.get("length_m", point_distance_m(anchor, path_neighbor))),
                })

            if aligned_candidates:
                best = sorted(
                    aligned_candidates,
                    key=lambda item: (item["alignment_deg"], -item["length_m"]),
                )[0]
                # A single external anchor can still represent a real road
                # continuing into a bad micro-loop. Preserve the incident cycle
                # edge that best continues the outside road; only remove the
                # remaining loop edges. Isolated or poorly aligned loops keep the
                # previous drop-all behavior.
                if best["alignment_deg"] <= 35.0:
                    keep = {best["edge_key"]}
                    result["strategy"] = "single_anchor_keep_aligned_extension"
                    result["single_anchor"] = list(anchor)
                    result["single_anchor_keep_neighbor"] = list(best["neighbor"])
                    result["single_anchor_alignment_deg"] = float(round(best["alignment_deg"], 3))
                    result["single_anchor_candidates"] = [
                        {
                            "neighbor": list(item["neighbor"]),
                            "alignment_deg": float(round(item["alignment_deg"], 3)),
                            "length_m": float(round(item["length_m"], 3)),
                        }
                        for item in aligned_candidates
                    ]
                    result["keep_edge_keys"] = keep
                    result["drop_edge_keys"] = set(all_edge_keys) - keep
                    return result

        result["strategy"] = "drop_all_low_anchor"
        result["drop_edge_keys"] = set(all_edge_keys)
        return result

    if len(anchors) == 2:
        a, b = anchors[0], anchors[1]
        idx_a = cycle_nodes.index(a)
        idx_b = cycle_nodes.index(b)
        p1_nodes = _path_nodes_on_cycle(cycle_nodes, idx_a, idx_b)
        p2_nodes = _path_nodes_on_cycle(cycle_nodes, idx_b, idx_a)
        p1_edges = _path_edges_from_nodes(p1_nodes, edge_map)
        p2_edges = _path_edges_from_nodes(p2_nodes, edge_map)
        if not p1_edges or not p2_edges:
            result["strategy"] = "skip_missing_path"
            return result

        s1 = _path_score(p1_nodes, p1_edges, cycle_set, external_neighbors_fn)
        s2 = _path_score(p2_nodes, p2_edges, cycle_set, external_neighbors_fn)
        result["path_scores"] = {"p1": float(round(s1, 4)), "p2": float(round(s2, 4))}
        if s1 >= s2:
            keep = {canonical_edge_key(e["u"], e["v"]) for e in p1_edges}
            drop = {canonical_edge_key(e["u"], e["v"]) for e in p2_edges}
            result["strategy"] = "anchor_path_keep_p1"
        else:
            keep = {canonical_edge_key(e["u"], e["v"]) for e in p2_edges}
            drop = {canonical_edge_key(e["u"], e["v"]) for e in p1_edges}
            result["strategy"] = "anchor_path_keep_p2"
        if not drop or drop == keep:
            result["strategy"] = "skip_ambiguous_path"
            return result
        result["keep_edge_keys"] = keep
        result["drop_edge_keys"] = drop
        return result

    if max_support <= 0:
        result["strategy"] = "multi_anchor_drop_all"
        result["drop_edge_keys"] = set(all_edge_keys)
        return result

    branch_anchor_candidates = []
    for anchor in anchors:
        external_count = _external_neighbor_count(anchor, cycle_set, external_neighbors_fn)
        if external_count < 2:
            continue
        prev_node, next_node = _cycle_neighbors(cycle_nodes, anchor)
        incident_keys = {
            canonical_edge_key(anchor, prev_node),
            canonical_edge_key(anchor, next_node),
        }
        if not incident_keys.issubset(all_edge_keys):
            continue
        if len(all_edge_keys - incident_keys) < 2:
            continue

        prev_alignment = _best_outside_alignment(
            anchor,
            prev_node,
            cycle_set,
            external_neighbors_fn,
        )
        next_alignment = _best_outside_alignment(
            anchor,
            next_node,
            cycle_set,
            external_neighbors_fn,
        )
        incident_support = sum(support_by_key.get(key, 0) for key in incident_keys)
        # Only treat a multi-external anchor as a disposable branch when neither
        # incident cycle edge appears to continue an outside road/proposal.
        if incident_support > 0 or min(prev_alignment, next_alignment) <= 35.0:
            continue
        keep_nodes = _path_nodes_on_cycle(
            cycle_nodes,
            cycle_nodes.index(next_node),
            cycle_nodes.index(prev_node),
        )
        keep_edges = _path_edges_from_nodes(keep_nodes, edge_map)
        keep_score = _path_score(keep_nodes, keep_edges, cycle_set, external_neighbors_fn)
        branch_anchor_candidates.append({
            "anchor": anchor,
            "external_count": external_count,
            "incident_keys": incident_keys,
            "incident_support": incident_support,
            "prev_alignment_deg": prev_alignment,
            "next_alignment_deg": next_alignment,
            "keep_score": keep_score,
            "keep_nodes": keep_nodes,
        })

    if branch_anchor_candidates:
        best_branch = sorted(
            branch_anchor_candidates,
            key=lambda item: (
                -item["external_count"],
                -item["incident_support"],
                -item["keep_score"],
            ),
        )[0]
        result["strategy"] = "multi_anchor_drop_branch_node_edges"
        result["branch_anchor"] = list(best_branch["anchor"])
        result["branch_anchor_external_count"] = int(best_branch["external_count"])
        result["branch_anchor_incident_support"] = int(best_branch["incident_support"])
        result["branch_anchor_prev_alignment_deg"] = float(round(best_branch["prev_alignment_deg"], 3))
        result["branch_anchor_next_alignment_deg"] = float(round(best_branch["next_alignment_deg"], 3))
        result["branch_keep_path_score"] = float(round(best_branch["keep_score"], 4))
        result["branch_keep_nodes"] = [list(node) for node in best_branch["keep_nodes"]]
        result["drop_edge_keys"] = set(best_branch["incident_keys"])
        result["keep_edge_keys"] = set(all_edge_keys) - set(best_branch["incident_keys"])
        return result

    weakest = sorted(
        edge_map.values(),
        key=lambda e: (support_by_key[canonical_edge_key(e["u"], e["v"])], e["length_m"]),
    )[0]
    drop = {canonical_edge_key(weakest["u"], weakest["v"])}
    result["strategy"] = "multi_anchor_drop_weakest"
    result["keep_edge_keys"] = set(all_edge_keys) - set(drop)
    result["drop_edge_keys"] = set(drop)
    return result
