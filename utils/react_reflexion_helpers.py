import atexit
import json
import os
import re
import sys
from datetime import datetime

import geopandas as gpd
import pandas as pd
from shapely.geometry import LineString

from utils.read_config import load_from_config, save_to_config


RUN_OUTPUT_ROOT = "./topomap_environment/output"
COORD_MATCH_TOLERANCE = 1e-9


def original_edge_delete_key(record):
    if not isinstance(record, dict):
        return None
    edge_key = record.get("edge_key")
    if edge_key:
        try:
            normalized = sorted(
                (round(float(pt[0]), 12), round(float(pt[1]), 12))
                for pt in edge_key
                if len(pt) >= 2
            )
            if len(normalized) >= 2:
                return ("edge_key", tuple(normalized))
        except Exception:
            pass
    coords = record.get("coords")
    if isinstance(coords, list) and len(coords) >= 2:
        try:
            endpoints = [coords[0], coords[-1]]
            normalized = sorted(
                (round(float(pt[0]), 12), round(float(pt[1]), 12))
                for pt in endpoints
                if len(pt) >= 2
            )
            if len(normalized) >= 2:
                return ("coords", tuple(normalized))
        except Exception:
            pass
    u = record.get("u")
    v = record.get("v")
    if u is not None and v is not None:
        try:
            normalized = sorted(
                (round(float(pt[0]), 12), round(float(pt[1]), 12))
                for pt in (u, v)
                if len(pt) >= 2
            )
            if len(normalized) >= 2:
                return ("uv", tuple(normalized))
        except Exception:
            pass
    fid = record.get("fid")
    return ("fid", int(fid)) if fid is not None else None


def collect_original_edge_deletions_from_summary(summary):
    deletions = []
    if isinstance(summary, dict):
        direct = summary.get("delete_original_edges", [])
        if isinstance(direct, list):
            deletions.extend(direct)
        for action in summary.get("small_structure_actions", []) or []:
            if not isinstance(action, dict):
                continue
            removed_edges = action.get("removed_original_edges", [])
            if isinstance(removed_edges, list):
                deletions.extend(removed_edges)
            recommended = action.get("recommended_delete_edge")
            if isinstance(recommended, dict):
                deletions.append(recommended)

    accepted_delete_ids = set()
    rejected_delete_ids = set()
    if isinstance(summary, dict):
        accepted_delete_ids = {
            str(item)
            for item in summary.get("cluster_critic_accepted_original_edge_delete_ids", []) or []
        }
        rejected_delete_ids = {
            str(item)
            for item in summary.get("cluster_critic_rejected_original_edge_delete_ids", []) or []
        }

    seen = set()
    unique = []
    for item in deletions:
        if not isinstance(item, dict):
            continue
        key = original_edge_delete_key(item)
        if key is None:
            key = ("raw", json.dumps(item, sort_keys=True, ensure_ascii=False))
        if key in seen:
            continue
        seen.add(key)
        unique.append(item)

    if accepted_delete_ids:
        unique = [
            item
            for idx, item in enumerate(unique)
            if f"delete_{idx}" in accepted_delete_ids
        ]
    elif rejected_delete_ids:
        unique = [
            item
            for idx, item in enumerate(unique)
            if f"delete_{idx}" not in rejected_delete_ids
        ]
    return unique


def collect_all_original_edge_deletions():
    summary_history = load_from_config("CLUSTER_CONSOLIDATION_SUMMARY", {})
    if not isinstance(summary_history, dict):
        return []

    seen = set()
    all_deletions = []
    for summary in summary_history.values():
        for item in collect_original_edge_deletions_from_summary(summary):
            key = original_edge_delete_key(item)
            if key is None:
                key = ("raw", json.dumps(item, sort_keys=True, ensure_ascii=False))
            if key in seen:
                continue
            seen.add(key)
            all_deletions.append(item)
    return all_deletions


def line_from_original_delete_record(record):
    coords = record.get("coords")
    if isinstance(coords, list) and len(coords) >= 2:
        return LineString([tuple(pt) for pt in coords])
    u = record.get("u")
    v = record.get("v")
    if u is not None and v is not None:
        return LineString([tuple(u), tuple(v)])
    edge_key = record.get("edge_key")
    if isinstance(edge_key, list) and len(edge_key) >= 2:
        return LineString([tuple(edge_key[0]), tuple(edge_key[-1])])
    return None


def coords_from_original_delete_record(record):
    coords = record.get("coords")
    if isinstance(coords, list) and len(coords) >= 2:
        try:
            return [(float(pt[0]), float(pt[1])) for pt in coords if len(pt) >= 2]
        except Exception:
            return None
    u = record.get("u")
    v = record.get("v")
    if u is not None and v is not None:
        try:
            return [(float(u[0]), float(u[1])), (float(v[0]), float(v[1]))]
        except Exception:
            return None
    edge_key = record.get("edge_key")
    if isinstance(edge_key, list) and len(edge_key) >= 2:
        try:
            return [(float(edge_key[0][0]), float(edge_key[0][1])), (float(edge_key[-1][0]), float(edge_key[-1][1]))]
        except Exception:
            return None
    return None


def geometry_matches_delete_record(geom, record, tolerance=1e-9):
    if geom is None:
        return False
    target_line = line_from_original_delete_record(record)
    if target_line is None:
        return False
    try:
        reverse_line = LineString(list(target_line.coords)[::-1])
        return geom.equals_exact(target_line, tolerance) or geom.equals_exact(reverse_line, tolerance)
    except Exception:
        return False


def _coords_match(left, right, tolerance=COORD_MATCH_TOLERANCE):
    try:
        return (
            abs(float(left[0]) - float(right[0])) <= tolerance
            and abs(float(left[1]) - float(right[1])) <= tolerance
        )
    except Exception:
        return False


def _find_contiguous_coord_sequence(source_coords, target_coords, tolerance=COORD_MATCH_TOLERANCE):
    if not source_coords or not target_coords or len(target_coords) < 2:
        return None
    if len(target_coords) > len(source_coords):
        return None

    candidates = [target_coords, list(reversed(target_coords))]
    for candidate in candidates:
        last_start = len(source_coords) - len(candidate)
        for start_idx in range(last_start + 1):
            if all(
                _coords_match(source_coords[start_idx + offset], candidate[offset], tolerance)
                for offset in range(len(candidate))
            ):
                return start_idx, start_idx + len(candidate) - 1
    return None


def _valid_linestring_from_coords(coords):
    if len(coords) < 2:
        return None
    if all(_coords_match(coords[0], pt) for pt in coords[1:]):
        return None
    return LineString(coords)


def remove_original_subpath_from_linestring(geom, record, tolerance=COORD_MATCH_TOLERANCE):
    if geom is None or not isinstance(geom, LineString):
        return None

    source_coords = [(float(x), float(y)) for x, y in geom.coords]
    target_coords = coords_from_original_delete_record(record)
    match = _find_contiguous_coord_sequence(source_coords, target_coords, tolerance)
    if match is None:
        return None

    start_idx, end_idx = match
    if start_idx == 0 and end_idx == len(source_coords) - 1:
        return []

    parts = []
    left = _valid_linestring_from_coords(source_coords[:start_idx + 1])
    if left is not None:
        parts.append(left)
    right = _valid_linestring_from_coords(source_coords[end_idx:])
    if right is not None:
        parts.append(right)
    return parts


def _next_gdf_index(gdf):
    numeric_indices = []
    for idx in gdf.index:
        try:
            numeric_indices.append(int(idx))
        except (TypeError, ValueError):
            continue
    if numeric_indices:
        return max(numeric_indices) + 1
    return len(gdf.index)


def _replace_geometry_with_parts(gdf_stage, idx, parts):
    if not parts:
        return gdf_stage.drop(index=[idx], errors="ignore")

    gdf_stage = gdf_stage.copy()
    gdf_stage.at[idx, "geometry"] = parts[0]
    if len(parts) == 1:
        return gdf_stage

    row = gdf_stage.loc[idx].copy()
    rows_to_add = []
    next_idx = _next_gdf_index(gdf_stage)
    for geom in parts[1:]:
        new_row = row.copy()
        new_row["geometry"] = geom
        rows_to_add.append(gpd.GeoDataFrame([new_row], index=[next_idx], crs=gdf_stage.crs))
        next_idx += 1
    if rows_to_add:
        gdf_stage = gpd.GeoDataFrame(pd.concat([gdf_stage] + rows_to_add, ignore_index=False), crs=gdf_stage.crs)
    return gdf_stage


def apply_original_edge_deletions_to_gdf(gdf_stage, delete_records):
    if gdf_stage is None or gdf_stage.empty or not delete_records:
        return gdf_stage.copy() if gdf_stage is not None else gdf_stage, 0

    gdf_stage = gdf_stage.copy()
    applied_count = 0
    for record in delete_records:
        if not isinstance(record, dict):
            continue

        target_line = line_from_original_delete_record(record)
        matched = False
        if target_line is not None:
            for idx, geom in gdf_stage.geometry.items():
                if geometry_matches_delete_record(geom, record):
                    gdf_stage = gdf_stage.drop(index=[idx], errors="ignore")
                    matched = True
                    applied_count += 1
                    break

        if matched:
            continue

        candidate_indices = []
        fid = record.get("fid")
        if fid is not None:
            try:
                fid_int = int(fid)
                if fid_int in gdf_stage.index:
                    candidate_indices.append(fid_int)
            except Exception:
                pass
        candidate_indices.extend(idx for idx in gdf_stage.index if idx not in set(candidate_indices))

        for idx in candidate_indices:
            if idx not in gdf_stage.index:
                continue
            parts = remove_original_subpath_from_linestring(gdf_stage.at[idx, "geometry"], record)
            if parts is None:
                continue
            gdf_stage = _replace_geometry_with_parts(gdf_stage, idx, parts)
            matched = True
            applied_count += 1
            break

        if not matched and target_line is None:
            fid = record.get("fid")
            if fid is not None:
                try:
                    fid_int = int(fid)
                    if fid_int in gdf_stage.index:
                        gdf_stage = gdf_stage.drop(index=[fid_int], errors="ignore")
                        applied_count += 1
                except Exception:
                    pass

    if applied_count <= 0:
        return gdf_stage.copy(), 0
    return gdf_stage, applied_count


def apply_original_edge_deletions_to_shp(shp_path, delete_records):
    if not delete_records or not os.path.exists(shp_path):
        return 0
    try:
        gdf_stage = gpd.read_file(shp_path)
        gdf_stage, removed_count = apply_original_edge_deletions_to_gdf(gdf_stage, delete_records)
        if removed_count <= 0:
            print(
                f"[Warning] Original-edge delete records did not match any geometry in {shp_path}; "
                f"records={len(delete_records)}"
            )
            return 0
        gdf_stage.to_file(shp_path, encoding="utf-8")
        print(f"[Cluster Original-Edge Delete] Removed {removed_count} original edge(s) from {shp_path}")
        return removed_count
    except Exception as e:
        print(f"[Warning] Failed to apply original-edge deletions to {shp_path}: {e}")
        return 0


class StreamTee:
    """Mirror stream output to both console and log file."""
    def __init__(self, original_stream, log_file):
        self._original = original_stream
        self._log_file = log_file

    def write(self, data):
        try:
            self._original.write(data)
        except UnicodeEncodeError:
            encoding = getattr(self._original, "encoding", None) or getattr(sys.__stdout__, "encoding", None) or "utf-8"
            safe_data = data.encode(encoding, errors="replace").decode(encoding, errors="replace")
            self._original.write(safe_data)
        self._log_file.write(data)

    def flush(self):
        self._original.flush()
        self._log_file.flush()

    def isatty(self):
        try:
            return self._original.isatty()
        except Exception:
            return False


def enable_run_file_logging(log_dir: str):
    os.makedirs(log_dir, exist_ok=True)
    log_name = f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    log_path = os.path.join(log_dir, log_name)
    log_fp = open(log_path, "a", encoding="utf-8", buffering=1, errors="replace")

    original_stdout = sys.stdout
    original_stderr = sys.stderr
    sys.stdout = StreamTee(original_stdout, log_fp)
    sys.stderr = StreamTee(original_stderr, log_fp)

    def _restore():
        try:
            sys.stdout.flush()
            sys.stderr.flush()
        except Exception:
            pass
        sys.stdout = original_stdout
        sys.stderr = original_stderr
        try:
            log_fp.close()
        except Exception:
            pass

    atexit.register(_restore)
    return log_path


def sanitize_name(text: str) -> str:
    text = str(text).strip().lower()
    text = re.sub(r"[^a-zA-Z0-9._-]+", "_", text)
    return text.strip("_") or "default"


def setup_run_output_dirs(current_mode: str, current_set: str, output_root: str = RUN_OUTPUT_ROOT):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_tag = f"{sanitize_name(current_mode)}_{sanitize_name(current_set)}_{timestamp}"
    run_dir = os.path.join(output_root, run_tag)
    dirs = {
        "preprocess": os.path.join(run_dir, "01_preprocess"),
        "checkpoints": os.path.join(run_dir, "02_checkpoints"),
        "clusters": os.path.join(run_dir, "03_cluster_consolidation"),
        "final": os.path.join(run_dir, "04_final_maps"),
        "logs": os.path.join(run_dir, "05_logs"),
        "debug": os.path.join(run_dir, "06_debug_overlays"),
    }
    os.makedirs(run_dir, exist_ok=True)
    for d in dirs.values():
        os.makedirs(d, exist_ok=True)

    meta = {
        "run_dir": run_dir,
        "created_at": timestamp,
        "mode": current_mode,
        "set": current_set,
        "dirs": dirs
    }
    with open(os.path.join(run_dir, "run_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    with open(os.path.join(run_dir, "README.txt"), "w", encoding="utf-8") as f:
        f.write(
            "01_preprocess: preprocessing overlays and cleaned map\n"
            "02_checkpoints: periodic checkpoint shp/png outputs\n"
            "03_cluster_consolidation: per-cluster raw/final proposal artifacts\n"
            "04_final_maps: final baseline/ours maps and comparison figures\n"
            "05_logs: run log files if enabled\n"
            "06_debug_overlays: tool-level debug overlays\n"
        )
    return run_dir, dirs


PREPROCESS_STAGE_ORDER = [
    "raw_loaded",
    "after_relocate",
    "after_clean_isolated",
    "after_micro",
    "after_sidecar",
]


def normalize_preprocess_stage_name(stage_value):
    token = str(stage_value or "").strip().lower()
    aliases = {
        "raw": "raw_loaded",
        "raw_loaded": "raw_loaded",
        "relocate": "after_relocate",
        "after_relocate": "after_relocate",
        "clean": "after_clean_isolated",
        "clean_isolated": "after_clean_isolated",
        "after_clean_isolated": "after_clean_isolated",
        "micro": "after_micro",
        "after_micro": "after_micro",
        "sidecar": "after_sidecar",
        "after_sidecar": "after_sidecar",
    }
    return aliases.get(token, "raw_loaded")


def preprocess_stage_index(stage_name):
    try:
        return PREPROCESS_STAGE_ORDER.index(stage_name)
    except ValueError:
        return 0


def build_preprocess_snapshot_paths(snapshot_dir):
    os.makedirs(snapshot_dir, exist_ok=True)
    return {
        "raw_loaded": os.path.join(snapshot_dir, "00_raw_loaded.shp"),
        "after_relocate": os.path.join(snapshot_dir, "01_after_relocate.shp"),
        "after_clean_isolated": os.path.join(snapshot_dir, "02_after_clean_isolated.shp"),
        "after_micro": os.path.join(snapshot_dir, "03_after_micro.shp"),
        "after_sidecar": os.path.join(snapshot_dir, "04_after_sidecar.shp"),
    }


class ExperimentConfig:
    def __init__(self, mode="REFLEXION"):
        self.mode = mode.upper()

        if self.mode == "REACT":
            self.max_retries = 1
            self.use_global_memory = False
            self.description = "Baseline 1: No Reflexion, One-shot."
        elif self.mode == "SELF_CORRECTION":
            self.max_retries = 3
            self.use_global_memory = False
            self.description = "Baseline 2: Local Retry Only, No Memory Transfer."
        elif self.mode == "REFLEXION":
            self.max_retries = 3
            self.use_global_memory = True
            self.description = "Ours: Full Reflexion with Global Memory."
        else:
            raise ValueError(f"Unknown mode: {mode}")


def append_to_config_list(key, items_to_add):
    if not items_to_add:
        return
    current_list = load_from_config(key, [])
    current_list.extend(items_to_add)
    save_to_config(key, current_list)
