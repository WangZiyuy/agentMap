import math
import yaml
import os
import matplotlib.pyplot as plt
import numpy as np
import matplotlib.patches as mpatches
from shapely.geometry import LineString
from utils.read_config import load_from_config

# High-resolution presets for map visualizations
GLOBAL_FIGSIZE = (30, 30)
GLOBAL_DPI = 360
LOCAL_FIGSIZE = (10, 10)
LOCAL_DPI = 220
PREPROCESS_FIGSIZE = (24, 24)
PREPROCESS_DPI = 500
MICRO_CYCLE_FIGSIZE = (14, 14)
MICRO_CYCLE_DPI = 520


def _safe_savefig(fig, save_path, dpi, **kwargs):
    """
    Save preprocessing/debug figures without letting very large canvases abort the run.
    Matplotlib allocates the full raster buffer before writing; large figsize*dpi values
    can exceed memory on dense map overlays.
    """
    save_dir = os.path.dirname(save_path)
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
    dpi_candidates = [int(dpi), 180, 120]
    last_error = None
    for dpi_value in dpi_candidates:
        try:
            fig.savefig(save_path, dpi=max(60, int(dpi_value)), **kwargs)
            return dpi_value
        except MemoryError as exc:
            last_error = exc
            print(f"[Warning] savefig MemoryError at dpi={dpi_value}; retrying with lower dpi.")
        except Exception as exc:
            last_error = exc
            if "bad allocation" not in str(exc).lower():
                raise
            print(f"[Warning] savefig allocation failed at dpi={dpi_value}; retrying with lower dpi.")
    raise last_error


def collect_tool_aliases(tool_obj):
    """Collect case-insensitive aliases from the class, instance and decorated tool methods."""
    aliases = set()
    aliases.add(tool_obj.__class__.__name__.lower())
    for attr in ("name", "tool_name"):
        if hasattr(tool_obj, attr):
            val = getattr(tool_obj, attr)
            if isinstance(val, str) and val.strip():
                aliases.add(val.strip().lower())
    # Decorated methods may define additional tool aliases.
    if hasattr(tool_obj, "inference"):
        inf = getattr(tool_obj, "inference")
        if hasattr(inf, "name"):
            nm = getattr(inf, "name")
            if isinstance(nm, str) and nm.strip():
                aliases.add(nm.strip().lower())
        if hasattr(inf, "__dict__"):
            nm = inf.__dict__.get("name")
            if isinstance(nm, str) and nm.strip():
                aliases.add(nm.strip().lower())
    return aliases


def latlon_to_pixel(lat, lon, lat_min, lon_min, lat_max, lon_max, img_width, img_height):
    """Map geographic coordinates to pixels with the origin at the top left."""
    x_ratio = (lon - lon_min) / (lon_max - lon_min)
    y_ratio = (lat_max - lat) / (lat_max - lat_min)  # Image y increases downwards.

    pixel_x = int(x_ratio * img_width)
    pixel_y = int(y_ratio * img_height)

    return pixel_x, pixel_y


def haversine_distance(lon1, lat1, lon2, lat2):
    """Return the great-circle distance in metres."""
    lon1, lat1, lon2, lat2 = map(math.radians, [lon1, lat1, lon2, lat2])

    dlon = lon2 - lon1
    dlat = lat2 - lat1
    a = math.sin(dlat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
    c = 2 * math.asin(math.sqrt(a))

    R = 6371000
    return c * R


def visualize_node_clusters(clusters: dict, save_dir=None):
    """Plot node clusters by ID with a centre label and a hull where possible."""
    if not clusters:
        print("[Visual] No clusters to visualize.")
        return None

    if save_dir is None:
        exp_out_dir = load_from_config("EXP_OUTPUT_DIR", "./topomap_environment/output")
        save_dir = os.path.join(exp_out_dir, "01_preprocess", "base_nodes")

    os.makedirs(save_dir, exist_ok=True)

    plt.figure(figsize=(16, 16), dpi=300)

    num_clusters = len(clusters)
    colors = plt.cm.nipy_spectral(np.linspace(0, 1, num_clusters))

    all_x, all_y = [], []

    print(f"[Visual] Plotting {num_clusters} clusters...")

    for i, (cluster_id, nodes) in enumerate(clusters.items()):
        if not nodes:
            continue

        nodes_arr = np.array(nodes)
        xs = nodes_arr[:, 0]
        ys = nodes_arr[:, 1]

        all_x.extend(xs)
        all_y.extend(ys)

        plt.scatter(xs, ys, color=colors[i], label=f"ID {cluster_id}", s=100, edgecolors='black')

        center_x = np.mean(xs)
        center_y = np.mean(ys)
        plt.text(center_x, center_y, str(cluster_id), fontsize=12, fontweight='bold', color='red',
                 bbox=dict(facecolor='white', alpha=0.7, edgecolor='none', pad=1))

        if len(nodes) > 2:
            from scipy.spatial import ConvexHull
            try:
                hull = ConvexHull(nodes_arr)
                for simplex in hull.simplices:
                    plt.plot(nodes_arr[simplex, 0], nodes_arr[simplex, 1], color=colors[i], linestyle='--', alpha=0.5)
            except:
                pass  # Collinear clusters have no polygonal hull.

    plt.title(f"Base Nodes Clustering Result (Total: {num_clusters} Zones)", fontsize=16)
    plt.xlabel("Longitude")
    plt.ylabel("Latitude")
    plt.grid(True, linestyle=':', alpha=0.6)

    # Preserve the map aspect ratio.
    plt.axis('equal')

    save_path = os.path.join(save_dir, "cluster_visualization.png")
    _safe_savefig(plt.gcf(), save_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"[Visual] Cluster visualization saved to: {save_path}")
    return save_path


def visualize_cleaning_overlay(gdf_before, gdf_after, save_path):
    """Overlay the cleaned map in black on the original map in red to reveal removed segments."""
    fig, ax = plt.subplots(figsize=PREPROCESS_FIGSIZE, dpi=PREPROCESS_DPI)

    if gdf_before is not None and not gdf_before.empty:
        gdf_before.plot(ax=ax, linewidth=1.1, color='red', alpha=0.55, zorder=1)

    if gdf_after is not None and not gdf_after.empty:
        gdf_after.plot(ax=ax, linewidth=1.0, color='black', alpha=1.0, zorder=2)

    red_patch = mpatches.Patch(color='red', label='Removed Noise (Deleted)')
    black_patch = mpatches.Patch(color='black', label='Kept Roads (Retained)')
    ax.legend(handles=[red_patch, black_patch], loc='lower right', fontsize='medium')

    ax.set_title("Noise Cleaning Result: Red Segments were Removed")
    ax.set_axis_off()

    _safe_savefig(fig, save_path, dpi=PREPROCESS_DPI, bbox_inches='tight')
    plt.close(fig)
    print(f"Comparison overlay saved to {save_path}")


def visualize_micro_clean_overlay(gdf_before, vis_records, save_path):
    """
    Visualize micro-structure cleaning details:
    - Light gray: original roads
    - Red: removed micro lines
    - Orange dashed: adjusted line (before)
    - Blue: adjusted line (after)
    """
    fig, ax = plt.subplots(figsize=PREPROCESS_FIGSIZE, dpi=PREPROCESS_DPI)

    if gdf_before is not None and not gdf_before.empty:
        gdf_before.plot(ax=ax, linewidth=0.9, color='lightgray', alpha=0.9, zorder=1)

    vis_records = vis_records or {}
    removed_lines = vis_records.get("removed_lines", []) or []
    adjusted_lines = vis_records.get("adjusted_lines", []) or []

    for coords in removed_lines:
        if not coords or len(coords) < 2:
            continue
        try:
            line = LineString(coords)
            xs, ys = line.xy
            ax.plot(xs, ys, color='red', linewidth=1.25, alpha=0.95, zorder=3)
        except Exception:
            continue

    for item in adjusted_lines:
        before_coords = item.get("before_coords", []) if isinstance(item, dict) else []
        after_coords = item.get("after_coords", []) if isinstance(item, dict) else []
        if before_coords and len(before_coords) >= 2:
            try:
                before_line = LineString(before_coords)
                xs, ys = before_line.xy
                ax.plot(xs, ys, color='orange', linewidth=1.1, linestyle='--', alpha=0.9, zorder=4)
            except Exception:
                pass
        if after_coords and len(after_coords) >= 2:
            try:
                after_line = LineString(after_coords)
                xs, ys = after_line.xy
                ax.plot(xs, ys, color='blue', linewidth=1.2, alpha=0.95, zorder=5)
            except Exception:
                pass

    gray_patch = mpatches.Patch(color='lightgray', label='Original Roads')
    red_patch = mpatches.Patch(color='red', label='Removed Micro Structures')
    orange_patch = mpatches.Patch(color='orange', label='Adjusted (Before)')
    blue_patch = mpatches.Patch(color='blue', label='Adjusted (After)')
    ax.legend(handles=[gray_patch, red_patch, orange_patch, blue_patch], loc='lower right', fontsize='medium')

    ax.set_title("Micro Structure Cleaning Overlay")
    ax.set_axis_off()

    _safe_savefig(fig, save_path, dpi=PREPROCESS_DPI, bbox_inches='tight')
    plt.close(fig)
    print(f"Micro-clean overlay saved: {save_path}")


def visualize_micro_cycle_cases(gdf_before, cycle_records, save_dir, max_cases=200):
    """
    Save one figure per processed micro-cycle for easier inspection.
    - Gray: local background roads
    - Orange: cycle edges (context)
    - Red: dropped edges
    - Blue: kept path edges (when strategy keeps a path)
    """
    cycle_records = cycle_records or []
    if gdf_before is None or gdf_before.empty or not cycle_records:
        return {"saved_count": 0, "note": "No cycle records to visualize."}

    os.makedirs(save_dir, exist_ok=True)

    def _iter_lines(geom):
        if geom is None or geom.is_empty:
            return []
        if geom.geom_type == "LineString":
            return [geom]
        if geom.geom_type == "MultiLineString":
            return list(geom.geoms)
        return []

    saved_count = 0
    for rec_idx, rec in enumerate(cycle_records, start=1):
        if saved_count >= int(max_cases):
            break
        if not isinstance(rec, dict):
            continue

        rec_type = str(rec.get("type", "unknown"))
        all_fids = list(rec.get("all_fids", []) or [])
        drop_fids = set(rec.get("drop_fids", []) or [])
        keep_fids = set(rec.get("keep_path_fids", []) or [])

        line_items = []
        if rec_type == "graph_cycle":
            for fid in all_fids:
                if fid not in gdf_before.index:
                    continue
                geom = gdf_before.at[fid, "geometry"]
                for ln in _iter_lines(geom):
                    if fid in drop_fids:
                        style = ("red", 1.8, 0.98, 6)
                    elif fid in keep_fids:
                        style = ("blue", 1.8, 0.98, 5)
                    else:
                        style = ("orange", 1.4, 0.95, 4)
                    line_items.append((ln, style))
        elif rec_type == "single_geom_loop":
            row_idx = rec.get("row_index")
            if row_idx in gdf_before.index:
                geom = gdf_before.at[row_idx, "geometry"]
                for ln in _iter_lines(geom):
                    line_items.append((ln, ("red", 1.8, 0.98, 6)))
        else:
            continue

        if not line_items:
            continue

        minx = min(item[0].bounds[0] for item in line_items)
        miny = min(item[0].bounds[1] for item in line_items)
        maxx = max(item[0].bounds[2] for item in line_items)
        maxy = max(item[0].bounds[3] for item in line_items)

        span = max(maxx - minx, maxy - miny)
        pad = max(0.000025, 0.65 * span)
        x0, x1 = minx - pad, maxx + pad
        y0, y1 = miny - pad, maxy + pad

        fig, ax = plt.subplots(figsize=MICRO_CYCLE_FIGSIZE, dpi=MICRO_CYCLE_DPI)

        try:
            local_bg = gdf_before.cx[x0:x1, y0:y1]
        except Exception:
            local_bg = gdf_before
        if local_bg is not None and not local_bg.empty:
            local_bg.plot(ax=ax, linewidth=1.0, color='lightgray', alpha=0.75, zorder=1)

        for ln, style in line_items:
            color, lw, alpha, z = style
            xs, ys = ln.xy
            ax.plot(xs, ys, color=color, linewidth=max(lw * 1.45, 2.0), alpha=alpha, zorder=z)

        title_items = [f"Micro Cycle #{rec_idx}", f"type={rec_type}"]
        if "iteration" in rec:
            title_items.append(f"iter={rec.get('iteration')}")
        if "strategy" in rec:
            title_items.append(f"strategy={rec.get('strategy')}")
        if "area_m2" in rec:
            title_items.append(f"area={rec.get('area_m2')}m2")
        ax.set_title(" | ".join(title_items), fontsize=10)
        ax.set_axis_off()

        legend_handles = [
            mpatches.Patch(color='lightgray', label='Local Roads'),
            mpatches.Patch(color='orange', label='Cycle Context'),
            mpatches.Patch(color='red', label='Dropped'),
            mpatches.Patch(color='blue', label='Kept Path'),
        ]
        ax.legend(handles=legend_handles, loc='lower right', fontsize='small')

        if "iteration" in rec:
            out_name = f"micro_cycle_iter{int(rec.get('iteration', 0)):02d}_{saved_count + 1:03d}.png"
        else:
            out_name = f"micro_cycle_{saved_count + 1:03d}.png"
        out_path = os.path.join(save_dir, out_name)
        _safe_savefig(fig, out_path, dpi=MICRO_CYCLE_DPI, bbox_inches='tight')
        plt.close(fig)
        saved_count += 1

    print(f"Micro-cycle case figures saved: {saved_count} -> {save_dir}")
    return {"saved_count": saved_count, "output_dir": save_dir}


def visualize_relocation_overlay(gdf_base, relocated_records, unresolved_records, save_path):
    """Show the network in grey, original fragments in red and relocated fragments in blue."""
    fig, ax = plt.subplots(figsize=PREPROCESS_FIGSIZE, dpi=PREPROCESS_DPI)

    if gdf_base is not None and not gdf_base.empty:
        gdf_base.plot(ax=ax, linewidth=0.9, color='lightgray', alpha=0.9, zorder=1)

    for record in unresolved_records or []:
        coords = record.get("coords", [])
        if len(coords) >= 2:
            unresolved_line = LineString(coords)
            xs, ys = unresolved_line.xy
            ax.plot(xs, ys, color='green', linewidth=1.2, linestyle='-', alpha=0.95, zorder=2)

    for record in relocated_records or []:
        before_coords = record.get("before_coords", [])
        after_coords = record.get("after_coords", [])
        if len(before_coords) >= 2:
            before_line = LineString(before_coords)
            xs, ys = before_line.xy
            ax.plot(xs, ys, color='red', linewidth=1.25, linestyle='-', alpha=0.95, zorder=3)
        if len(after_coords) >= 2:
            after_line = LineString(after_coords)
            xs, ys = after_line.xy
            ax.plot(xs, ys, color='blue', linewidth=1.25, linestyle='-', alpha=0.95, zorder=4)
            if len(before_coords) >= 2:
                before_center = before_line.centroid
                after_center = after_line.centroid
                ax.annotate(
                    "",
                    xy=(after_center.x, after_center.y),
                    xytext=(before_center.x, before_center.y),
                    arrowprops=dict(arrowstyle="->", color="purple", lw=0.7, alpha=0.9),
                )

    gray_patch = mpatches.Patch(color='lightgray', label='Current Roads')
    green_patch = mpatches.Patch(color='green', label='Detected But Not Relocated')
    red_patch = mpatches.Patch(color='red', label='Before Relocation')
    blue_patch = mpatches.Patch(color='blue', label='After Relocation')
    purple_patch = mpatches.Patch(color='purple', label='Relocation Direction')
    ax.legend(handles=[gray_patch, green_patch, red_patch, blue_patch, purple_patch], loc='lower right', fontsize='medium')

    ax.set_title("Misaligned Fragment Relocation: Green=Detected, Red=Before, Blue=After")
    ax.set_axis_off()

    _safe_savefig(fig, save_path, dpi=PREPROCESS_DPI, bbox_inches='tight')
    plt.close(fig)
    print(f"Relocation overlay saved to {save_path}")


def visualize_merge_overlay(gdf_base, merged_groups_detail, save_path):
    """
    Visualize dead-end node merge results:
    - Gray lines: current roads
    - Red points: original endpoints in merge groups (before)
    - Blue points: merged representative nodes (after)
    """
    fig, ax = plt.subplots(figsize=PREPROCESS_FIGSIZE, dpi=PREPROCESS_DPI)

    if gdf_base is not None and not gdf_base.empty:
        gdf_base.plot(ax=ax, linewidth=0.9, color='lightgray', alpha=0.9, zorder=1)

    merged_groups_detail = merged_groups_detail or []
    for group in merged_groups_detail:
        rep = group.get("representative")
        members = group.get("members", [])
        if not rep or len(rep) < 2:
            continue

        rep_lon = float(rep[0])
        rep_lat = float(rep[1])
        member_xy = []

        for member in members:
            if not member or len(member) < 2:
                continue
            mem_lon = float(member[0])
            mem_lat = float(member[1])
            member_xy.append((mem_lon, mem_lat))
            # Use red "x" markers for pre-merge nodes so they remain visible
            # even when the merged node is very close.
            ax.scatter(
                mem_lon,
                mem_lat,
                color='red',
                marker='x',
                s=28,
                alpha=1.0,
                linewidths=1.0,
                zorder=6
            )

        # If this is a 2-node merge group, draw a short red dashed segment to make the "before pair" explicit.
        if len(member_xy) == 2:
            ax.plot(
                [member_xy[0][0], member_xy[1][0]],
                [member_xy[0][1], member_xy[1][1]],
                color='red',
                linewidth=1.1,
                linestyle='--',
                alpha=0.9,
                zorder=2
            )

        ax.scatter(
            rep_lon,
            rep_lat,
            color='blue',
            s=24,
            edgecolors='white',
            linewidths=0.5,
            zorder=5
        )

    gray_patch = mpatches.Patch(color='lightgray', label='Current Roads')
    red_patch = mpatches.Patch(color='red', label='Before Merge Nodes')
    blue_patch = mpatches.Patch(color='blue', label='After Merge Node')
    ax.legend(handles=[gray_patch, red_patch, blue_patch], loc='lower right', fontsize='medium')

    ax.set_title(f"Nearby Dead-end Node Merge Overlay (groups={len(merged_groups_detail)})")
    ax.set_axis_off()

    _safe_savefig(fig, save_path, dpi=PREPROCESS_DPI, bbox_inches='tight')
    plt.close(fig)
    print(f"Merge overlay saved to {save_path}")


def visualize_added_connections(
    gdf_original,
    gdf_optimized,
    save_path,
    title="Agent Added Connections",
    local_view=False,
    local_padding_ratio=0.35,
    local_min_padding=0.00025,
    focus_gdf=None,
):
    """Highlight added segments in red against the original road network."""
    figure_size = LOCAL_FIGSIZE if local_view else GLOBAL_FIGSIZE
    figure_dpi = LOCAL_DPI if local_view else GLOBAL_DPI
    fig, ax = plt.subplots(figsize=figure_size, dpi=figure_dpi)

    def _collect_added_edge_endpoints(geoms):
        start_pts, end_pts = [], []
        for geom in geoms:
            if geom is None or geom.is_empty:
                continue

            line_geoms = list(geom.geoms) if hasattr(geom, "geoms") else [geom]
            for line in line_geoms:
                if not isinstance(line, LineString):
                    continue
                coords = list(line.coords)
                if len(coords) < 2:
                    continue
                start_pts.append(coords[0])
                end_pts.append(coords[-1])
        return start_pts, end_pts

    def _apply_local_extent(focus_gdf):
        if focus_gdf is None or focus_gdf.empty:
            return
        minx, miny, maxx, maxy = focus_gdf.total_bounds
        width = max(maxx - minx, 1e-9)
        height = max(maxy - miny, 1e-9)
        pad_x = max(width * local_padding_ratio, local_min_padding)
        pad_y = max(height * local_padding_ratio, local_min_padding)
        ax.set_xlim(minx - pad_x, maxx + pad_x)
        ax.set_ylim(miny - pad_y, maxy + pad_y)

    if gdf_original is not None and not gdf_original.empty:
        gdf_original.plot(ax=ax, linewidth=0.9, color='black', alpha=0.52, zorder=1)

    # Prefer explicit optimized features when available.

    if 'type' in gdf_optimized.columns:
        added_edges = gdf_optimized[gdf_optimized['type'] == 'optimized']
    else:
        # Use geometry comparisons for untyped layers.
        added_edges = gdf_optimized[~gdf_optimized.geometry.isin(gdf_original.geometry)]

    if added_edges is not None and not added_edges.empty:
        added_edges.plot(
            ax=ax,
            linewidth=1.0,
            color='red',
            alpha=0.95,
            zorder=3,
        )

        start_pts, end_pts = _collect_added_edge_endpoints(added_edges.geometry)
        if start_pts:
            start_x, start_y = zip(*start_pts)
            ax.scatter(
                start_x,
                start_y,
                s=6,
                c='#ffd84d',
                edgecolors='none',
                linewidths=0,
                alpha=0.95,
                zorder=4,
                label='Added Connection Start',
            )
        if end_pts:
            end_x, end_y = zip(*end_pts)
            ax.scatter(
                end_x,
                end_y,
                s=4.5,
                c='white',
                edgecolors='none',
                linewidths=0,
                alpha=0.98,
                zorder=5,
                label='Added Connection End',
            )

    if local_view:
        # Cluster artifact shapefiles may be full-map snapshots containing
        # optimized edges from previous clusters. Prefer explicit focus
        # geometries from the current cluster proposals when available.
        if focus_gdf is not None and not getattr(focus_gdf, "empty", True):
            _apply_local_extent(focus_gdf)
        else:
            _apply_local_extent(added_edges)

    black_patch = mpatches.Patch(color='black', label='Original Roads')
    red_patch = mpatches.Patch(color='red', label='Agent Added Connections')
    start_patch = plt.Line2D([0], [0], marker='o', color='w', label='Added Connection Start',
                             markerfacecolor='#ffd84d', markeredgecolor='none',
                             markeredgewidth=0, markersize=4)
    end_patch = plt.Line2D([0], [0], marker='o', color='w', label='Added Connection End',
                           markerfacecolor='white', markeredgecolor='none',
                           markeredgewidth=0, markersize=3.5)
    ax.legend(handles=[black_patch, red_patch, start_patch, end_patch], loc='lower right', fontsize='large')

    ax.set_title(title, fontsize=20)
    ax.set_axis_off()

    if local_view:
        _safe_savefig(fig, save_path, dpi=figure_dpi, bbox_inches='tight')
    else:
        _safe_savefig(fig, save_path, dpi=figure_dpi, bbox_inches='tight')
    plt.close(fig)
    print(f"[Visualization] Added-connection figure saved: {save_path}")
