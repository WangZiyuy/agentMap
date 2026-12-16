import json
import os
import math
import traceback

import geopandas as gpd
import matplotlib.pyplot as plt
from shapely.geometry import LineString

from topomap_environment.map_env import MapEnvironment
from topomap_environment.map_env_wrapper import MapEnvWrapper
from topomap_agent.custom_map_tools import ConnectSegment
from utils.read_config import delete_from_config, load_from_config, save_to_config
from utils.react_reflexion_helpers import (
    apply_original_edge_deletions_to_gdf,
    apply_original_edge_deletions_to_shp,
    collect_all_original_edge_deletions,
    collect_original_edge_deletions_from_summary,
    line_from_original_delete_record,
)
from utils.utils import visualize_added_connections


CLUSTER_CRITIC_COLOR_PALETTE = [
    "#D62728",
    "#2CA02C",
    "#1F77B4",
    "#9467BD",
    "#FF7F0E",
    "#17BECF",
    "#E377C2",
    "#BCBD22",
    "#8C564B",
    "#7F7F7F",
    "#AEC7E8",
    "#FF9896",
    "#98DF8A",
    "#C5B0D5",
    "#C49C94",
    "#F7B6D2",
]

CLUSTER_CRITIC_STAGE_STYLES = {
    "final": {
        "linestyle": "solid",
        "linewidth": 3.0,
        "label": "postprocessed proposal",
    },
    "suppressed": {
        "linestyle": "dashed",
        "linewidth": 3.0,
        "label": "suppressed proposal",
    },
    "delete": {
        "linestyle": "dotted",
        "linewidth": 3.0,
        "label": "original edge deletion recommendation",
    },
}


THREE_STAGE_MAP_FILES = {
    "baseline": "map_baseline_worker.shp",
    "cluster": "map_cluster_consolidated.shp",
    "ours": "map_ours_reflexion.shp",
}

THREE_STAGE_VIS_FILES = {
    "baseline": "vis_1_worker_baseline.png",
    "cluster": "vis_2_cluster_consolidated.png",
    "ours": "vis_3_ours_reflexion.png",
}


def _build_map_from_config_key(active_after_clean_shp, config_key, out_shp, traj_folder=None, cache_dir=None):
    env = MapEnvironment()
    env._load_map(active_after_clean_shp)
    wrapper = MapEnvWrapper(env, traj_folder=traj_folder, cache_dir=cache_dir)
    ConnectSegment(env=wrapper).inference(f"{config_key} | {out_shp}")


def _write_base_map(active_after_clean_shp, out_shp):
    gpd.read_file(active_after_clean_shp).to_file(out_shp, encoding="utf-8")


def _write_map_from_proposals(
        active_after_clean_shp,
        proposals,
        temp_key,
        out_shp,
        traj_folder=None,
        cache_dir=None,
):
    save_to_config(temp_key, proposals)
    try:
        if proposals:
            _build_map_from_config_key(active_after_clean_shp, temp_key, out_shp, traj_folder, cache_dir)
        else:
            _write_base_map(active_after_clean_shp, out_shp)
    finally:
        delete_from_config(temp_key)


def _focus_gdf_from_proposals(proposals, crs=None):
    proposals = proposals if isinstance(proposals, list) else []
    lines = [_proposal_line(p) for p in proposals]
    lines = [line for line in lines if line is not None and not line.is_empty]
    if not lines:
        return None
    try:
        return gpd.GeoDataFrame(geometry=lines, crs=crs)
    except Exception:
        return None


def _visualize_stage(gdf_original, shp_path, png_path, title, local_view=False, focus_gdf=None):
    if not os.path.exists(shp_path):
        return False
    gdf_stage = gpd.read_file(shp_path)
    has_added_edges = False
    if not gdf_stage.empty:
        if "type" in gdf_stage.columns:
            has_added_edges = gdf_stage["type"].astype(str).isin({"optimized", "candidate", "new_connection", "flow_virtual"}).any()
        if not has_added_edges and "id" in gdf_stage.columns:
            edge_ids = gdf_stage["id"].astype(str)
            has_added_edges = (
                edge_ids.isin({"new_connection", "flow_virtual"}).any()
                or edge_ids.str.contains("new_connection", regex=False).any()
            )
    if not has_added_edges:
        try:
            if os.path.exists(png_path):
                os.remove(png_path)
        except Exception:
            pass
        return False
    visualize_added_connections(
        gdf_original=gdf_original,
        gdf_optimized=gdf_stage,
        save_path=png_path,
        title=title,
        local_view=local_view,
        focus_gdf=focus_gdf,
    )
    return True


def save_three_stage_map_artifacts(
        out_dir,
        active_after_clean_shp,
        title_suffix="",
        generate_png=True,
        traj_folder=None,
        cache_dir=None,
):
    os.makedirs(out_dir, exist_ok=True)

    paths = {
        "baseline_shp": os.path.join(out_dir, THREE_STAGE_MAP_FILES["baseline"]),
        "cluster_shp": os.path.join(out_dir, THREE_STAGE_MAP_FILES["cluster"]),
        "ours_shp": os.path.join(out_dir, THREE_STAGE_MAP_FILES["ours"]),
        "baseline_png": os.path.join(out_dir, THREE_STAGE_VIS_FILES["baseline"]),
        "cluster_png": os.path.join(out_dir, THREE_STAGE_VIS_FILES["cluster"]),
        "ours_png": os.path.join(out_dir, THREE_STAGE_VIS_FILES["ours"]),
    }

    cluster_raw_history = load_from_config("CLUSTER_RAW_PROPOSALS", {})
    cluster_raw_proposals = _flatten_cluster_proposals(cluster_raw_history)
    _write_map_from_proposals(
        active_after_clean_shp,
        cluster_raw_proposals,
        "__THREE_STAGE_WORKER_RAW_PROPOSALS",
        paths["baseline_shp"],
        traj_folder,
        cache_dir,
    )

    cluster_final_history = load_from_config("CLUSTER_FINAL_PROPOSALS", {})
    cluster_final_proposals = _flatten_cluster_proposals(cluster_final_history)
    cluster_original_edge_deletions = collect_all_original_edge_deletions()
    _write_map_from_proposals(
        active_after_clean_shp,
        cluster_final_proposals,
        "__THREE_STAGE_CLUSTER_CONSOLIDATED_PROPOSALS",
        paths["cluster_shp"],
        traj_folder,
        cache_dir,
    )
    apply_original_edge_deletions_to_shp(paths["cluster_shp"], cluster_original_edge_deletions)

    _build_map_from_config_key(
        active_after_clean_shp,
        "CRITIC_CONNECT_LIST",
        paths["ours_shp"],
        traj_folder,
        cache_dir,
    )
    apply_original_edge_deletions_to_shp(paths["ours_shp"], cluster_original_edge_deletions)

    if generate_png:
        if not os.path.exists(active_after_clean_shp):
            raise FileNotFoundError(f"Clean base map not found: {active_after_clean_shp}")
        gdf_clean_base = gpd.read_file(active_after_clean_shp)
        gdf_clean_after_cluster_delete, _ = apply_original_edge_deletions_to_gdf(
            gdf_clean_base,
            cluster_original_edge_deletions,
        )

        suffix = f" {title_suffix}" if title_suffix else ""
        _visualize_stage(
            gdf_clean_base,
            paths["baseline_shp"],
            paths["baseline_png"],
            f"Baseline: TopoMapAgent Only{suffix}",
        )
        _visualize_stage(
            gdf_clean_after_cluster_delete,
            paths["cluster_shp"],
            paths["cluster_png"],
            f"Cluster-Consolidated Proposals{suffix}",
        )
        _visualize_stage(
            gdf_clean_after_cluster_delete,
            paths["ours_shp"],
            paths["ours_png"],
            f"Ours: Reflexion + Critic{suffix}",
        )

    paths["cluster_original_edge_deletions"] = cluster_original_edge_deletions
    return paths


def save_checkpoint_maps(cluster_count, output_dirs, active_after_clean_shp):
    out_dir = os.path.join(output_dirs["checkpoints"], f"cluster_{int(cluster_count):03d}")

    print("\n" + "=" * 40)
    print(f"[Checkpoint] Generating comparison maps at cluster {cluster_count}.")
    print(f"[Checkpoint] Output dir: {out_dir}")

    try:
        save_three_stage_map_artifacts(
            out_dir,
            active_after_clean_shp,
            generate_png=False,
        )
        print("[Checkpoint] Maps saved.")
    except Exception as e:
        print(f"[Checkpoint] Save failed: {e}")
    print("=" * 40 + "\n")


def save_and_visualize_checkpoint(cluster_count, output_dirs, active_after_clean_shp, current_mode):
    out_dir = os.path.join(output_dirs["checkpoints"], f"cluster_{int(cluster_count):03d}")

    print("\n" + "=" * 50)
    print(f"[Checkpoint] Cluster progress: {cluster_count}. Generating maps and visualizations.")
    print(f"[Checkpoint] Output dir: {out_dir}")
    print("=" * 50)

    try:
        save_three_stage_map_artifacts(
            out_dir,
            active_after_clean_shp,
            title_suffix=f"({current_mode} - {cluster_count} Clusters)",
            generate_png=True,
        )
        print("   -> Checkpoint SHP files and comparison images saved.")
    except Exception as e:
        print(f"[Checkpoint] Failed: {e}")
        traceback.print_exc()


def _flatten_cluster_proposals(cluster_history):
    proposals = []
    if isinstance(cluster_history, dict):
        def _sort_key(value):
            text = str(value)
            return (0, int(text)) if text.isdigit() else (1, text)

        for cluster_id in sorted(cluster_history.keys(), key=_sort_key):
            items = cluster_history.get(cluster_id, [])
            if isinstance(items, list):
                proposals.extend(items)
    elif isinstance(cluster_history, list):
        proposals = cluster_history
    return proposals


def save_cluster_consolidation_artifacts(
        cluster_id,
        trial_idx,
        output_dirs,
        active_after_clean_shp,
        current_mode,
        current_set,
        critic_proposals=None,
        include_raw_final=True,
        write_critic_output=True,
        save_overview=True,
):
    cluster_id = str(cluster_id)
    raw_history = load_from_config("CLUSTER_RAW_PROPOSALS", {})
    final_history = load_from_config("CLUSTER_FINAL_PROPOSALS", {})
    suppressed_history = load_from_config("CLUSTER_SUPPRESSED_PROPOSALS", {})
    summary_history = load_from_config("CLUSTER_CONSOLIDATION_SUMMARY", {})

    raw_proposals = raw_history.get(cluster_id, [])
    final_proposals = final_history.get(cluster_id, [])
    suppressed_proposals = suppressed_history.get(cluster_id, []) if isinstance(suppressed_history, dict) else []
    critic_proposals = critic_proposals if isinstance(critic_proposals, list) else None
    summary = summary_history.get(cluster_id, {})

    original_edge_deletions = collect_original_edge_deletions_from_summary(summary)

    has_any_proposals = (
        (include_raw_final and (bool(raw_proposals) or bool(final_proposals)))
        or (write_critic_output and critic_proposals is not None)
        or (save_overview and (bool(final_proposals) or bool(suppressed_proposals) or bool(original_edge_deletions)))
    )
    if not has_any_proposals:
        print(
            f"[Cluster Artifacts] Skip cluster {cluster_id} trial {trial_idx}: "
            "no raw/final proposals and no critic output requested, so no artifacts are generated."
        )
        return

    out_dir = os.path.join(output_dirs["clusters"], f"cluster_{cluster_id}")
    os.makedirs(out_dir, exist_ok=True)

    trial_tag = f"trial_{trial_idx}"
    raw_json = os.path.join(out_dir, f"{trial_tag}_raw_proposals.json")
    final_json = os.path.join(out_dir, f"{trial_tag}_final_proposals.json")
    critic_json = os.path.join(out_dir, f"{trial_tag}_critic_proposals.json")
    summary_json = os.path.join(out_dir, f"{trial_tag}_summary.json")
    raw_shp = os.path.join(out_dir, f"{trial_tag}_raw.shp")
    final_shp = os.path.join(out_dir, f"{trial_tag}_final.shp")
    critic_shp = os.path.join(out_dir, f"{trial_tag}_critic.shp")
    raw_png = os.path.join(out_dir, f"{trial_tag}_raw.png")
    final_png = os.path.join(out_dir, f"{trial_tag}_final.png")
    critic_png = os.path.join(out_dir, f"{trial_tag}_critic.png")
    critic_overview_png = os.path.join(out_dir, f"{trial_tag}_cluster_critic_overview.png")

    if include_raw_final:
        with open(raw_json, "w", encoding="utf-8") as f:
            json.dump(raw_proposals, f, ensure_ascii=False, indent=2)
        with open(final_json, "w", encoding="utf-8") as f:
            json.dump(final_proposals, f, ensure_ascii=False, indent=2)
    if write_critic_output and critic_proposals is not None:
        with open(critic_json, "w", encoding="utf-8") as f:
            json.dump(critic_proposals, f, ensure_ascii=False, indent=2)
    with open(summary_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    temp_raw_key = f"__VIS_RAW_CLUSTER_{cluster_id}"
    temp_final_key = f"__VIS_FINAL_CLUSTER_{cluster_id}"
    temp_critic_key = f"__VIS_CRITIC_CLUSTER_{cluster_id}"
    if include_raw_final:
        save_to_config(temp_raw_key, raw_proposals)
        save_to_config(temp_final_key, final_proposals)
    if write_critic_output and critic_proposals is not None:
        save_to_config(temp_critic_key, critic_proposals)

    try:
        if include_raw_final:
            _write_map_from_proposals(active_after_clean_shp, raw_proposals, temp_raw_key, raw_shp)
            _write_map_from_proposals(active_after_clean_shp, final_proposals, temp_final_key, final_shp)

        if write_critic_output and critic_proposals is not None:
            _write_map_from_proposals(active_after_clean_shp, critic_proposals, temp_critic_key, critic_shp)

        if include_raw_final:
            apply_original_edge_deletions_to_shp(final_shp, original_edge_deletions)
        if write_critic_output and critic_proposals is not None:
            apply_original_edge_deletions_to_shp(critic_shp, original_edge_deletions)

        if os.path.exists(active_after_clean_shp):
            gdf_clean_base = gpd.read_file(active_after_clean_shp)
            gdf_clean_after_delete, _ = apply_original_edge_deletions_to_gdf(
                gdf_clean_base,
                original_edge_deletions
            )
            if include_raw_final:
                _visualize_cluster_stage(
                    cluster_id,
                    "raw",
                    raw_proposals,
                    gdf_clean_base,
                    raw_shp,
                    raw_png,
                    f"Cluster {cluster_id} Raw Proposals ({current_mode}/{current_set}, Trial {trial_idx})",
                )
                _visualize_cluster_stage(
                    cluster_id,
                    "final",
                    final_proposals,
                    gdf_clean_after_delete,
                    final_shp,
                    final_png,
                    f"Cluster {cluster_id} Final Proposals ({current_mode}/{current_set}, Trial {trial_idx})",
                )
            if write_critic_output and critic_proposals is not None:
                _visualize_cluster_stage(
                    cluster_id,
                    "critic",
                    critic_proposals,
                    gdf_clean_after_delete,
                    critic_shp,
                    critic_png,
                    f"Cluster {cluster_id} Critic Approved ({current_mode}/{current_set}, Trial {trial_idx})",
                )
            if save_overview:
                final_overview_label = (
                    "raw critic candidate"
                    if isinstance(summary, dict) and summary.get("postprocess_skipped")
                    else "postprocessed proposal"
                )
                _visualize_cluster_critic_overview(
                    cluster_id=cluster_id,
                    final_proposals=final_proposals,
                    suppressed_proposals=suppressed_proposals,
                    original_edge_deletions=original_edge_deletions,
                    gdf_original=gdf_clean_base,
                    png_path=critic_overview_png,
                    final_label=final_overview_label,
                    title=(
                        f"Cluster {cluster_id} Critic Overview "
                        f"({current_mode}/{current_set}, Trial {trial_idx})"
                    ),
                )
    except Exception as e:
        print(f"[Warning] Failed to save cluster visualization artifacts for cluster {cluster_id}: {e}")
    finally:
        try:
            delete_from_config(temp_raw_key)
            delete_from_config(temp_final_key)
            delete_from_config(temp_critic_key)
        except Exception:
            pass


def _visualize_cluster_stage(cluster_id, stage_name, proposals, gdf_original, shp_path, png_path, title):
    if not proposals:
        try:
            if os.path.exists(png_path):
                os.remove(png_path)
        except Exception as e:
            print(f"[Warning] Failed to remove empty cluster {cluster_id} {stage_name} PNG: {e}")
        return False
    try:
        crs = None
        if gdf_original is not None and getattr(gdf_original, "crs", None) is not None:
            crs = gdf_original.crs
        focus_gdf = _focus_gdf_from_proposals(proposals, crs=crs)
        if focus_gdf is None or getattr(focus_gdf, "empty", True):
            try:
                if os.path.exists(png_path):
                    os.remove(png_path)
            except Exception as e:
                print(f"[Warning] Failed to remove geometry-less cluster {cluster_id} {stage_name} PNG: {e}")
            return False
        return _visualize_stage(
            gdf_original=gdf_original,
            shp_path=shp_path,
            png_path=png_path,
            title=title,
            local_view=True,
            focus_gdf=focus_gdf,
        )
    except Exception as e:
        print(f"[Warning] Failed to save cluster {cluster_id} {stage_name} PNG: {e}")
        return False


def _proposal_line(proposal):
    try:
        base = proposal.get("base_node")
        target = proposal.get("target_node")
        if base is None or target is None:
            return None
        return LineString([tuple(base), tuple(target)])
    except Exception:
        return None


def _line_bounds(lines):
    xs = []
    ys = []
    for line in lines:
        if line is None or line.is_empty:
            continue
        for x, y in line.coords:
            xs.append(float(x))
            ys.append(float(y))
    if not xs or not ys:
        return None
    return min(xs), min(ys), max(xs), max(ys)


def _expand_bounds(bounds, ratio=0.25):
    minx, miny, maxx, maxy = bounds
    width = max(maxx - minx, 1e-5)
    height = max(maxy - miny, 1e-5)
    pad_x = width * float(ratio)
    pad_y = height * float(ratio)
    return minx - pad_x, miny - pad_y, maxx + pad_x, maxy + pad_y


def _plot_labeled_line(ax, line, visual_id, style, label_text=None, label_offset=0.0):
    if line is None or line.is_empty:
        return
    xs, ys = zip(*list(line.coords))
    ax.plot(
        xs,
        ys,
        color=style["color"],
        linestyle=style["linestyle"],
        linewidth=style["linewidth"],
        solid_capstyle="round",
        zorder=4,
    )
    mid = line.interpolate(0.5, normalized=True)
    label_text = str(label_text or visual_id)
    coords = list(line.coords)
    if len(coords) >= 2:
        dx = float(coords[-1][0]) - float(coords[0][0])
        dy = float(coords[-1][1]) - float(coords[0][1])
        length = math.hypot(dx, dy) or 1.0
        nx = -dy / length
        ny = dx / length
    else:
        nx, ny = 0.0, 1.0
    label_x = mid.x + nx * float(label_offset)
    label_y = mid.y + ny * float(label_offset)
    if label_offset:
        ax.plot(
            [mid.x, label_x],
            [mid.y, label_y],
            color=style["color"],
            linewidth=0.45,
            alpha=0.7,
            zorder=4,
        )
    ax.text(
        label_x,
        label_y,
        label_text,
        fontsize=6.5,
        color=style["color"],
        weight="bold",
        ha="center",
        va="center",
        bbox={
            "facecolor": "white",
            "edgecolor": style["color"],
            "alpha": 0.88,
            "boxstyle": "round,pad=0.18",
        },
        zorder=5,
    )


def _short_visual_id(stage, idx):
    prefix = {
        "final": "F",
        "suppressed": "S",
        "delete": "D",
    }.get(stage, "?")
    return f"{prefix}{idx}"


def _critic_item_visual_style(stage, local_index, color_index):
    style = dict(CLUSTER_CRITIC_STAGE_STYLES[stage])
    style["color"] = CLUSTER_CRITIC_COLOR_PALETTE[int(color_index) % len(CLUSTER_CRITIC_COLOR_PALETTE)]
    style["visual_label"] = _short_visual_id(stage, local_index)
    return style


def _label_offset_for(bounds, idx):
    minx, miny, maxx, maxy = bounds
    span = max(maxx - minx, maxy - miny, 1e-5)
    direction = -1 if idx % 2 else 1
    magnitude = 0.018 + 0.012 * (idx % 4)
    return direction * span * magnitude


def _add_id_table(ax, rows):
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    if not rows:
        ax.text(0.0, 1.0, "No critic items", ha="left", va="top", fontsize=8)
        return

    y = 1.0
    row_step = min(0.055, 0.92 / max(len(rows), 1))
    ax.text(0.0, y, "ID map", ha="left", va="top", fontsize=9, weight="bold")
    y -= row_step * 1.1
    for short_id, full_id, label, color, linestyle in rows:
        if y < 0.02:
            ax.text(0.0, y, "...", ha="left", va="top", fontsize=8)
            break
        ax.plot([0.0, 0.12], [y - 0.013, y - 0.013], color=color, linestyle=linestyle, linewidth=2.2)
        ax.text(
            0.16,
            y,
            f"{short_id} = {full_id}",
            ha="left",
            va="top",
            fontsize=7.2,
            color=color,
            weight="bold",
        )
        ax.text(0.16, y - row_step * 0.42, label, ha="left", va="top", fontsize=6.3, color="#333333")
        y -= row_step


def _visualize_cluster_critic_overview(
        cluster_id,
        final_proposals,
        suppressed_proposals,
        original_edge_deletions,
        gdf_original,
        png_path,
        final_label,
        title,
):
    final_proposals = final_proposals if isinstance(final_proposals, list) else []
    suppressed_proposals = suppressed_proposals if isinstance(suppressed_proposals, list) else []
    original_edge_deletions = original_edge_deletions if isinstance(original_edge_deletions, list) else []

    final_lines = [_proposal_line(p) for p in final_proposals]
    suppressed_lines = [_proposal_line(p) for p in suppressed_proposals]
    delete_lines = [line_from_original_delete_record(record) for record in original_edge_deletions]
    focus_bounds = _line_bounds(final_lines + suppressed_lines + delete_lines)
    if focus_bounds is None:
        return False

    bounds = _expand_bounds(focus_bounds, ratio=0.75)
    fig, (ax, table_ax) = plt.subplots(
        1,
        2,
        figsize=(12, 7),
        dpi=260,
        gridspec_kw={"width_ratios": [4.7, 1.35], "wspace": 0.03},
    )
    try:
        if gdf_original is not None and not gdf_original.empty:
            minx, miny, maxx, maxy = bounds
            try:
                clipped = gdf_original.cx[minx:maxx, miny:maxy]
            except Exception:
                clipped = gdf_original
            if clipped is not None and not clipped.empty:
                clipped.plot(ax=ax, linewidth=1.05, color="#666666", alpha=0.5, zorder=1)

        id_rows = []
        color_index = 0
        for idx, line in enumerate(final_lines):
            style = _critic_item_visual_style("final", idx, color_index)
            style["label"] = final_label
            short_id = style["visual_label"]
            _plot_labeled_line(
                ax,
                line,
                f"final_{idx}",
                style,
                label_text=short_id,
                label_offset=_label_offset_for(bounds, idx),
            )
            id_rows.append((short_id, f"final_{idx}", style["label"], style["color"], style["linestyle"]))
            color_index += 1
        for idx, line in enumerate(suppressed_lines):
            style = _critic_item_visual_style("suppressed", idx, color_index)
            short_id = style["visual_label"]
            _plot_labeled_line(
                ax,
                line,
                f"suppressed_{idx}",
                style,
                label_text=short_id,
                label_offset=_label_offset_for(bounds, idx + len(final_lines)),
            )
            id_rows.append((short_id, f"suppressed_{idx}", style["label"], style["color"], style["linestyle"]))
            color_index += 1
        for idx, line in enumerate(delete_lines):
            style = _critic_item_visual_style("delete", idx, color_index)
            short_id = style["visual_label"]
            _plot_labeled_line(
                ax,
                line,
                f"delete_{idx}",
                style,
                label_text=short_id,
                label_offset=_label_offset_for(bounds, idx + len(final_lines) + len(suppressed_lines)),
            )
            id_rows.append((short_id, f"delete_{idx}", style["label"], style["color"], style["linestyle"]))
            color_index += 1

        handles = []
        for key in ("final", "suppressed", "delete"):
            style = CLUSTER_CRITIC_STAGE_STYLES[key]
            label = final_label if key == "final" else style["label"]
            handles.append(plt.Line2D(
                [0],
                [0],
                color="#333333",
                linestyle=style["linestyle"],
                linewidth=style["linewidth"],
                label=label,
            ))
        ax.legend(handles=handles, loc="lower right", fontsize=7, framealpha=0.82)
        ax.set_title(title, fontsize=10)
        ax.set_xlim(bounds[0], bounds[2])
        ax.set_ylim(bounds[1], bounds[3])
        ax.set_aspect("auto")
        ax.set_axis_off()
        _add_id_table(table_ax, id_rows)
        os.makedirs(os.path.dirname(png_path), exist_ok=True)
        fig.savefig(png_path, bbox_inches="tight")
        print(f"[Cluster Critic Overview] Saved: {png_path}")
        return True
    except Exception as e:
        print(f"[Warning] Failed to save cluster {cluster_id} critic overview PNG: {e}")
        return False
    finally:
        plt.close(fig)
