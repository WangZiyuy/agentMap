import math
import os
from collections import defaultdict

import geopandas as gpd
import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd
from shapely.geometry import LineString, MultiLineString

from utils.utils import _safe_savefig


def _node_key(coord, precision=3):
    return (round(float(coord[0]), precision), round(float(coord[1]), precision))


def _iter_lines(geom):
    if geom is None or geom.is_empty:
        return
    if isinstance(geom, LineString):
        yield geom
    elif isinstance(geom, MultiLineString):
        for line in geom.geoms:
            if not line.is_empty:
                yield line


def _line_length(coords):
    total = 0.0
    for a, b in zip(coords[:-1], coords[1:]):
        total += math.hypot(b[0] - a[0], b[1] - a[1])
    return total


def _point_line_distance(p, a, c):
    ax, ay = a
    cx, cy = c
    px, py = p
    vx, vy = cx - ax, cy - ay
    denom = vx * vx + vy * vy
    if denom <= 1e-9:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * vx + (py - ay) * vy) / denom))
    qx, qy = ax + t * vx, ay + t * vy
    return math.hypot(px - qx, py - qy)


def _angle_deg(a, b, c):
    bax, bay = a[0] - b[0], a[1] - b[1]
    bcx, bcy = c[0] - b[0], c[1] - b[1]
    la = math.hypot(bax, bay)
    lc = math.hypot(bcx, bcy)
    if la <= 1e-9 or lc <= 1e-9:
        return 180.0
    cosv = max(-1.0, min(1.0, (bax * bcx + bay * bcy) / (la * lc)))
    return math.degrees(math.acos(cosv))


def _build_graph(gdf):
    graph = nx.Graph()
    node_coords = {}
    occurrences = defaultdict(list)

    for row_idx, geom in gdf.geometry.items():
        for part_idx, line in enumerate(_iter_lines(geom) or []):
            coords = list(line.coords)
            for coord_idx, coord in enumerate(coords):
                key = _node_key(coord)
                node_coords.setdefault(key, (float(coord[0]), float(coord[1])))
                occurrences[key].append((row_idx, part_idx, coord_idx))
                graph.add_node(key)
            for a, b in zip(coords[:-1], coords[1:]):
                ka = _node_key(a)
                kb = _node_key(b)
                if ka == kb:
                    continue
                length = math.hypot(float(b[0]) - float(a[0]), float(b[1]) - float(a[1]))
                if graph.has_edge(ka, kb):
                    graph[ka][kb]["length"] = min(graph[ka][kb]["length"], length)
                else:
                    graph.add_edge(ka, kb, length=length)

    return graph, node_coords, occurrences


def _project_to_metric(gdf):
    original_crs = gdf.crs
    work = gdf.copy()
    if work.crs is None:
        work = work.set_crs(epsg=4326, allow_override=True)
        original_crs = work.crs

    try:
        metric_crs = work.estimate_utm_crs()
    except Exception:
        metric_crs = None
    if metric_crs is None:
        metric_crs = "EPSG:3857"
    return work.to_crs(metric_crs), original_crs


def _replace_and_remove_coords(geom, move_map, remove_keys):
    def convert_line(line):
        new_coords = []
        for coord in line.coords:
            key = _node_key(coord)
            if key in remove_keys:
                continue
            new_coord = move_map.get(key, (float(coord[0]), float(coord[1])))
            if not new_coords or _node_key(new_coords[-1]) != _node_key(new_coord):
                new_coords.append(new_coord)
        if len(new_coords) < 2:
            return None
        return LineString(new_coords)

    if isinstance(geom, LineString):
        return convert_line(geom)
    if isinstance(geom, MultiLineString):
        parts = [convert_line(line) for line in geom.geoms]
        parts = [part for part in parts if part is not None and len(part.coords) >= 2]
        if not parts:
            return None
        if len(parts) == 1:
            return parts[0]
        return MultiLineString(parts)
    return geom


def _edge_key(a, b):
    return tuple(sorted((_node_key(a), _node_key(b))))


def _remove_segments_from_line(line, drop_edges):
    coords = [(float(x), float(y)) for x, y in line.coords]
    parts = []
    current = []

    for idx, coord in enumerate(coords):
        if not current:
            current.append(coord)
        if idx == len(coords) - 1:
            break

        next_coord = coords[idx + 1]
        if _edge_key(coord, next_coord) in drop_edges:
            if len(current) >= 2:
                parts.append(LineString(current))
            current = [next_coord]
        else:
            current.append(next_coord)

    if len(current) >= 2:
        parts.append(LineString(current))
    return parts


def _remove_segments_from_geom(geom, drop_edges):
    if isinstance(geom, LineString):
        parts = _remove_segments_from_line(geom, drop_edges)
    elif isinstance(geom, MultiLineString):
        parts = []
        for line in geom.geoms:
            parts.extend(_remove_segments_from_line(line, drop_edges))
    else:
        return geom

    if not parts:
        return None
    if len(parts) == 1:
        return parts[0]
    return MultiLineString(parts)


def _find_edge_source_row(gdf, edge):
    for row_idx, geom in gdf.geometry.items():
        for line in _iter_lines(geom) or []:
            coords = list(line.coords)
            for a, b in zip(coords[:-1], coords[1:]):
                if _edge_key(a, b) == edge:
                    return row_idx
    return None


def _collapse_short_degree2_kinks(gdf, max_chain_len_m, lateral_tol_m, angle_gate_deg):
    graph, node_coords, _ = _build_graph(gdf)
    locked_nodes = set()
    drop_edges = set()
    new_edges = []
    records = []

    for node in list(graph.nodes()):
        if node in locked_nodes or graph.degree(node) != 2:
            continue
        nbs = list(graph.neighbors(node))
        if len(nbs) != 2:
            continue
        a_key, c_key = nbs[0], nbs[1]
        if a_key in locked_nodes or c_key in locked_nodes:
            continue
        a = node_coords[a_key]
        b = node_coords[node]
        c = node_coords[c_key]
        ab = math.hypot(b[0] - a[0], b[1] - a[1])
        bc = math.hypot(c[0] - b[0], c[1] - b[1])
        total = ab + bc
        if total > max_chain_len_m:
            continue
        direct = math.hypot(c[0] - a[0], c[1] - a[1])
        if direct <= 0.5:
            continue
        lateral = _point_line_distance(b, a, c)
        angle = _angle_deg(a, b, c)
        deflection = abs(180.0 - angle)
        if lateral > lateral_tol_m and deflection > angle_gate_deg:
            continue
        locked_nodes.update({a_key, node, c_key})
        ab_edge = _edge_key(a, b)
        bc_edge = _edge_key(b, c)
        drop_edges.update({ab_edge, bc_edge})
        new_edges.append((a, c, ab_edge, bc_edge))
        records.append({
            "type": "degree2_kink_collapse",
            "node": [b[0], b[1]],
            "from": [a[0], a[1]],
            "to": [c[0], c[1]],
            "chain_len_m": round(total, 3),
            "direct_len_m": round(direct, 3),
            "lateral_m": round(lateral, 3),
            "deflection_deg": round(deflection, 2),
        })

    refined = gdf.copy()
    refined["geometry"] = refined.geometry.apply(lambda geom: _remove_segments_from_geom(geom, drop_edges))
    refined = refined[refined.geometry.notnull()].copy()

    new_rows = []
    for a, c, ab_edge, bc_edge in new_edges:
        source_idx = _find_edge_source_row(gdf, ab_edge)
        if source_idx is None:
            source_idx = _find_edge_source_row(gdf, bc_edge)
        if source_idx is not None and source_idx in gdf.index:
            row = gdf.loc[source_idx].copy()
        else:
            row = gdf.iloc[0].copy()
        row["geometry"] = LineString([a, c])
        if "type" in row.index and (row.get("type") is None or str(row.get("type")).lower() == "nan"):
            row["type"] = "geometry_refined"
        new_rows.append(row)

    if new_rows:
        new_gdf = gpd.GeoDataFrame(new_rows, columns=refined.columns, crs=refined.crs)
        start_idx = int(max(list(refined.index) + list(gdf.index)) + 1) if len(gdf.index) else 0
        new_gdf.index = range(start_idx, start_idx + len(new_gdf))
        refined = gpd.GeoDataFrame(pd.concat([refined, new_gdf]), crs=refined.crs)

    return refined, records


def _regularize_junction_stars(gdf, star_radius_m, max_move_m):
    graph, node_coords, _ = _build_graph(gdf)
    move_map = {}
    records = []

    hubs = sorted(
        [node for node in graph.nodes() if graph.degree(node) >= 3],
        key=lambda n: graph.degree(n),
        reverse=True,
    )

    for hub in hubs:
        if hub in move_map:
            continue
        hub_coord = node_coords[hub]
        for nb in list(graph.neighbors(hub)):
            if nb in move_map or graph.degree(nb) != 2:
                continue
            nb_coord = node_coords[nb]
            edge_len = math.hypot(nb_coord[0] - hub_coord[0], nb_coord[1] - hub_coord[1])
            if edge_len > star_radius_m or edge_len > max_move_m:
                continue

            outer = [x for x in graph.neighbors(nb) if x != hub]
            if len(outer) != 1:
                continue
            outer_coord = node_coords[outer[0]]
            if math.hypot(outer_coord[0] - hub_coord[0], outer_coord[1] - hub_coord[1]) <= 0.5:
                continue

            move_map[nb] = hub_coord
            records.append({
                "type": "junction_star_regularize",
                "from": [nb_coord[0], nb_coord[1]],
                "to": [hub_coord[0], hub_coord[1]],
                "hub_degree": int(graph.degree(hub)),
                "moved_node_degree": int(graph.degree(nb)),
                "move_m": round(edge_len, 3),
            })

    refined = gdf.copy()
    refined["geometry"] = refined.geometry.apply(lambda geom: _replace_and_remove_coords(geom, move_map, set()))
    refined = refined[refined.geometry.notnull()].copy()
    return refined, records


def visualize_geometry_refinement(before_gdf, after_gdf, save_path, changed_before=None, changed_after=None):
    fig, ax = plt.subplots(figsize=(20, 20))
    before_gdf.plot(
        ax=ax,
        color="#111111",
        linewidth=0.35,
        alpha=0.75,
        label="Original roads",
        zorder=1,
    )

    if changed_before is not None and len(changed_before) > 0:
        changed_before.plot(
            ax=ax,
            color="#ff1f1f",
            linewidth=0.85,
            alpha=0.95,
            label="Before refinement",
            zorder=3,
        )
    if changed_after is not None and len(changed_after) > 0:
        changed_after.plot(
            ax=ax,
            color="#00b050",
            linewidth=0.85,
            alpha=0.95,
            label="After refinement",
            zorder=4,
        )

    ax.set_aspect("equal", adjustable="box")
    ax.set_axis_off()
    handles, labels = ax.get_legend_handles_labels()
    if handles:
        ax.legend(loc="lower right", frameon=True, fontsize=12)
    _safe_savefig(fig, save_path, dpi=500, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    return save_path


def refine_final_map_geometry(
    input_shp,
    output_shp=None,
    visual_path=None,
    max_kink_chain_len_m=8.0,
    kink_lateral_tol_m=2.0,
    kink_angle_gate_deg=35.0,
    star_radius_m=4.0,
    star_max_move_m=4.0,
):
    if not input_shp or not os.path.exists(input_shp):
        raise FileNotFoundError(f"Input shapefile not found: {input_shp}")

    if output_shp is None:
        base, _ = os.path.splitext(input_shp)
        output_shp = f"{base}_geometry_refined.shp"
    if visual_path is None:
        base, _ = os.path.splitext(output_shp)
        visual_path = f"{base}_overlay.png"

    gdf = gpd.read_file(input_shp)
    metric_gdf, original_crs = _project_to_metric(gdf)
    before_metric = metric_gdf.copy()

    after_kink, kink_records = _collapse_short_degree2_kinks(
        metric_gdf,
        max_chain_len_m=float(max_kink_chain_len_m),
        lateral_tol_m=float(kink_lateral_tol_m),
        angle_gate_deg=float(kink_angle_gate_deg),
    )
    after_star, star_records = _regularize_junction_stars(
        after_kink,
        star_radius_m=float(star_radius_m),
        max_move_m=float(star_max_move_m),
    )

    changed_mask = []
    for idx, before_geom in before_metric.geometry.items():
        after_geom = after_star.geometry.get(idx)
        changed_mask.append(after_geom is not None and not before_geom.equals_exact(after_geom, tolerance=0.01))
    changed_indices = [idx for idx, changed in zip(before_metric.index, changed_mask) if changed]
    added_indices = [idx for idx in after_star.index if idx not in before_metric.index]
    changed_before = before_metric.loc[changed_indices].copy() if changed_indices else before_metric.iloc[0:0].copy()
    changed_after_indices = changed_indices + added_indices
    changed_after = after_star.loc[changed_after_indices].copy() if changed_after_indices else after_star.iloc[0:0].copy()

    output_gdf = after_star.to_crs(original_crs) if original_crs is not None else after_star
    output_dir = os.path.dirname(output_shp)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    output_gdf.to_file(output_shp, driver="ESRI Shapefile", encoding="utf-8")

    visualize_geometry_refinement(before_metric, after_star, visual_path, changed_before, changed_after)

    return {
        "status": "success",
        "input_shp": input_shp,
        "output_shp": output_shp,
        "visual_path": visual_path,
        "kink_collapsed_count": len(kink_records),
        "star_regularized_count": len(star_records),
        "changed_feature_count": len(changed_indices),
        "parameters": {
            "max_kink_chain_len_m": float(max_kink_chain_len_m),
            "kink_lateral_tol_m": float(kink_lateral_tol_m),
            "kink_angle_gate_deg": float(kink_angle_gate_deg),
            "star_radius_m": float(star_radius_m),
            "star_max_move_m": float(star_max_move_m),
        },
        "records": kink_records + star_records,
    }
