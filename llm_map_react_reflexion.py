import logging
import os
import re
from pathlib import Path
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
import json
from utils.read_config import load_from_config, save_to_config, read_config
from utils.react_reflexion_helpers import (
    ExperimentConfig,
    append_to_config_list,
    build_preprocess_snapshot_paths as _build_preprocess_snapshot_paths,
    collect_original_edge_deletions_from_summary as _collect_original_edge_deletions_from_summary,
    enable_run_file_logging,
    normalize_preprocess_stage_name as _normalize_preprocess_stage_name,
    preprocess_stage_index as _preprocess_stage_index,
    setup_run_output_dirs,
)
from utils.react_artifact_helpers import (
    save_and_visualize_checkpoint,
    save_checkpoint_maps,
    save_cluster_consolidation_artifacts,
    save_three_stage_map_artifacts,
)
from utils.utils import (
    visualize_cleaning_overlay,
    visualize_micro_clean_overlay,
    visualize_micro_cycle_cases,
    visualize_relocation_overlay,
    visualize_merge_overlay,
)
from topomap_environment.map_env import MapEnvironment
from topomap_environment.map_env_wrapper import MapEnvWrapper
from topomap_agent.map_agent import TopoMapAgent
from topomap_agent.cluster_critic_agent import ClusterCriticAgent
from topomap_agent.custom_map_tools import (
    GetBaseNodes,
    AnalyzeClusterConnections,
    GenerateFlowVirtualCandidates,
    ConsolidateClusterProposals,
    CleanMicroStructures,
    RelocateMisalignedFragments,
    PruneSidecarFragments,
    CleanIsolatedFragments,
    SaveMap
)
from reflection_manager import ReflexionManager

_log = logging.getLogger(__name__)

RUN_OUTPUT_ROOT = "./topomap_environment/output"
RUN_OUTPUT_DIR = RUN_OUTPUT_ROOT
OUTPUT_DIRS = {
    "preprocess": RUN_OUTPUT_ROOT,
    "checkpoints": RUN_OUTPUT_ROOT,
    "clusters": RUN_OUTPUT_ROOT,
    "final": RUN_OUTPUT_ROOT,
    "logs": RUN_OUTPUT_ROOT,
    "debug": RUN_OUTPUT_ROOT,
}


def _get_active_after_clean_shp():
    configured = str(load_from_config("CURRENT_AFTER_CLEAN_SHP", "") or "").strip()
    if configured and os.path.exists(configured):
        return configured
    return os.path.join(OUTPUT_DIRS["preprocess"], "after_clean.shp")


def _cluster_slice_from_text(text):
    raw = str(text or "").strip()
    if raw.startswith("[") and raw.endswith("]"):
        raw = raw[1:-1].strip()
    if not re.fullmatch(r"-?\d*\s*:\s*-?\d*(\s*:\s*-?\d*)?", raw):
        return None

    parts = [part.strip() for part in raw.split(":")]
    values = [int(part) if part else None for part in parts]
    while len(values) < 3:
        values.append(None)
    if values[2] == 0:
        raise ValueError(f"TARGET_CIDS slice step cannot be zero: {text!r}")
    return slice(values[0], values[1], values[2])


def _select_cluster_ids_from_config(all_cluster_ids):
    target = load_from_config("TARGET_CIDS", None)
    if target is None:
        return list(all_cluster_ids), "all(default)"

    if isinstance(target, str):
        text = target.strip()
        if not text or text.lower() in {"all", "*", "none", "null"}:
            return list(all_cluster_ids), "all"
        cluster_slice = _cluster_slice_from_text(text)
        if cluster_slice is not None:
            return list(all_cluster_ids[cluster_slice]), f"slice[{text.strip('[]')}]"
        if text.startswith("[") and text.endswith("]"):
            text = text[1:-1]
        requested_ids = [
            token.strip().strip("\"'")
            for token in re.split(r"[\s,]+", text)
            if token.strip()
        ]
    elif isinstance(target, (list, tuple)):
        if len(target) == 1:
            single = target[0]
            if isinstance(single, dict) and len(single) == 1:
                key, value = next(iter(single.items()))
                if value is None:
                    cluster_slice = _cluster_slice_from_text(f"{key}:")
                    if cluster_slice is not None:
                        return list(all_cluster_ids[cluster_slice]), f"slice[{key}:]"
            cluster_slice = _cluster_slice_from_text(single)
            if cluster_slice is not None:
                return list(all_cluster_ids[cluster_slice]), f"slice[{single}]"
        requested_ids = [str(item).strip().strip("\"'") for item in target if str(item).strip()]
    elif isinstance(target, dict):
        if "slice" in target:
            cluster_slice = _cluster_slice_from_text(target.get("slice"))
            if cluster_slice is None:
                raise ValueError(f"Invalid TARGET_CIDS slice: {target.get('slice')!r}")
            return list(all_cluster_ids[cluster_slice]), f"slice[{target.get('slice')}]"
        start = target.get("start", None)
        stop = target.get("stop", target.get("end", None))
        step = target.get("step", None)
        cluster_slice = slice(
            int(start) if start is not None else None,
            int(stop) if stop is not None else None,
            int(step) if step is not None else None,
        )
        if cluster_slice.step == 0:
            raise ValueError(f"TARGET_CIDS slice step cannot be zero: {target!r}")
        return list(all_cluster_ids[cluster_slice]), f"slice[{start}:{stop}:{step}]"
    else:
        requested_ids = [str(target).strip()]

    requested_set = {str(cid) for cid in requested_ids if str(cid)}
    selected = [cid for cid in all_cluster_ids if str(cid) in requested_set]
    missing = sorted(requested_set - {str(cid) for cid in all_cluster_ids})
    if missing:
        print(f"[Warning] TARGET_CIDS not found in generated clusters: {missing}")
    return selected, f"ids={sorted(requested_set)}"


def _prepare_critic_only_candidate_state(cluster_id, raw_proposals):
    """
    In critic-only mode, deterministic cluster postprocess is skipped. The critic
    reviews the worker's raw proposals directly, so expose those proposals through
    the same candidate slot the cluster critic already consumes.
    """
    cluster_id = str(cluster_id)
    raw_proposals = raw_proposals if isinstance(raw_proposals, list) else []

    final_history = load_from_config("CLUSTER_FINAL_PROPOSALS", {})
    if not isinstance(final_history, dict):
        final_history = {}
    final_history[cluster_id] = raw_proposals
    save_to_config("CLUSTER_FINAL_PROPOSALS", final_history)

    suppressed_history = load_from_config("CLUSTER_SUPPRESSED_PROPOSALS", {})
    if not isinstance(suppressed_history, dict):
        suppressed_history = {}
    suppressed_history[cluster_id] = []
    save_to_config("CLUSTER_SUPPRESSED_PROPOSALS", suppressed_history)

    summary_history = load_from_config("CLUSTER_CONSOLIDATION_SUMMARY", {})
    if not isinstance(summary_history, dict):
        summary_history = {}
    summary_history[cluster_id] = {
        "cluster_id": cluster_id,
        "branch": "critic_only",
        "postprocess_skipped": True,
        "raw_count": len(raw_proposals),
        "final_count": len(raw_proposals),
        "suppressed_count": 0,
        "suppressed_stage_counts": {},
        "removed_count": 0,
        "intersection_split_added_count": 0,
        "road_intersection_split_added_count": 0,
        "small_structure_actions": [],
        "delete_original_edges": [],
        "note": "USE_CRITIC_STAGE=true: deterministic postprocess skipped; critic reviews raw worker proposals directly.",
    }
    save_to_config("CLUSTER_CONSOLIDATION_SUMMARY", summary_history)


def _build_qwen(config):
    """Create the one client shared by the agent, vision tools and optional review."""
    qwen = config.get("Qwen")
    if not isinstance(qwen, dict):
        raise ValueError("Add the Qwen section from utils/config.example.yaml to utils/config.yaml.")
    for key in ("MODEL", "API_BASE", "API_KEY"):
        if not isinstance(qwen.get(key), str) or not qwen[key].strip():
            raise ValueError(f"Set Qwen.{key} in utils/config.yaml.")
    if type(qwen.get("MAX_TOKENS")) is not int or qwen["MAX_TOKENS"] <= 0:
        raise ValueError("Qwen.MAX_TOKENS must be a positive integer in utils/config.yaml.")
    return ChatOpenAI(
        model=qwen["MODEL"].strip(),
        openai_api_key=qwen["API_KEY"].strip(),
        openai_api_base=qwen["API_BASE"].strip(),
        max_tokens=qwen["MAX_TOKENS"],
        temperature=0.2,
    )


if __name__ == '__main__':
    config = read_config(include_state=False)
    if not config:
        raise ValueError("Copy utils/config.example.yaml to utils/config.yaml and configure it first.")
    vision_llm = _build_qwen(config)

    def _config_bool(value, default=True):
        if value is None:
            return bool(default)
        if isinstance(value, bool):
            return value
        if isinstance(value, (int, float)):
            return bool(value)
        return str(value).strip().lower() in {"1", "true", "yes", "y", "on"}

    def _config_path(name, default):
        value = str(config.get(name, "") or "").strip()
        return value if value else default

    def _cache_safe_name(value):
        value = str(value or "default").strip()
        value = re.sub(r"[^a-zA-Z0-9._-]+", "_", value)
        return value.strip("_") or "default"

    def _resolve_resume_run_ref(value, resume_stage):
        text = str(value or "").strip().strip("\"'")
        if not text:
            return None, None

        candidate = Path(text)
        if str(candidate).lower().endswith(".shp"):
            return str(candidate), None

        if not candidate.is_absolute():
            direct = Path(text)
            output_relative = Path(RUN_OUTPUT_ROOT) / text
            candidate = direct if direct.exists() else output_relative

        if candidate.exists() and candidate.is_file():
            return str(candidate), None

        snapshot_dir = candidate / "01_preprocess" / "stage_shp"
        stage_paths = {
            "raw_loaded": snapshot_dir / "00_raw_loaded.shp",
            "after_relocate": snapshot_dir / "01_after_relocate.shp",
            "after_clean_isolated": snapshot_dir / "02_after_clean_isolated.shp",
            "after_micro": snapshot_dir / "03_after_micro.shp",
            "after_sidecar": snapshot_dir / "04_after_sidecar.shp",
        }
        stage_path = stage_paths.get(resume_stage)
        return str(stage_path) if stage_path else None, str(candidate / "case_state.json")

    # Load agent workflow mode: "REACT", "SELF_CORRECTION", or "REFLEXION".
    CURRENT_MODE = config['CURRENT_MODE']
    CURRENT_SET = config['CURRENT_SET']
    USE_CRITIC_STAGE = _config_bool(config.get("USE_CRITIC_STAGE", True), default=True)
    MAP_SHP_PATH = _config_path("MAP_SHP_PATH", "")
    if not MAP_SHP_PATH:
        raise ValueError("Set MAP_SHP_PATH in utils/config.yaml to your input road shapefile.")
    TRAJ_DATA_DIR = _config_path("TRAJ_DATA_DIR", "./data/example/trajectories")
    TRAJ_CACHE_DIR = _config_path(
        "TRAJ_CACHE_DIR",
        os.path.join("./topomap_environment/trajectory_cache", _cache_safe_name(CURRENT_SET)),
    )
    exp_config = ExperimentConfig(CURRENT_MODE)
    RUN_OUTPUT_DIR, OUTPUT_DIRS = setup_run_output_dirs(CURRENT_MODE, CURRENT_SET)
    case_state_path = os.path.join(RUN_OUTPUT_DIR, "case_state.json")
    runtime_state_path = os.path.join(RUN_OUTPUT_DIR, "runtime_state.json")
    os.environ["TOPOMAP_CASE_STATE_PATH"] = case_state_path
    os.environ["TOPOMAP_RUNTIME_STATE_PATH"] = runtime_state_path
    # Reset per-run runtime state after the current run state path is known.
    save_to_config('MAP_AGENT_CONNECT_LIST', [])
    save_to_config('CRITIC_CONNECT_LIST', [])
    save_to_config('APPROVED_BASE_NODES', [])
    save_to_config('REJECTED_CONNECTIONS', {})
    save_to_config('LATEST_ANALYSIS_LOG', [])
    save_to_config('LATEST_ANALYSIS_LOG_RAW', [])
    save_to_config('CLUSTER_RAW_PROPOSALS', {})
    save_to_config('CLUSTER_FINAL_PROPOSALS', {})
    save_to_config('CLUSTER_SUPPRESSED_PROPOSALS', {})
    save_to_config('CLUSTER_CONSOLIDATION_SUMMARY', {})
    save_to_config('CLUSTER_CRITIC_RESULTS', {})
    save_to_config("EXP_OUTPUT_DIR", RUN_OUTPUT_DIR)
    save_to_config("EXP_OUTPUT_DIRS", OUTPUT_DIRS)
    run_log_path = enable_run_file_logging(OUTPUT_DIRS["logs"])
    save_to_config("CURRENT_RUN_LOG_PATH", run_log_path)
    print(f"\n>>> STARTING EXPERIMENT: {CURRENT_MODE} <<<")
    print(f"Description: {exp_config.description}")
    print(f"Max Retries: {exp_config.max_retries}, Global Memory: {exp_config.use_global_memory}\n")
    print(f"Use Critic Stage: {USE_CRITIC_STAGE}")
    print(f"Run Output Dir: {RUN_OUTPUT_DIR}")
    print(f"Case State Path: {case_state_path}")
    print(f"Runtime State Path: {runtime_state_path}")
    print(f"Run Log File: {run_log_path}")

    # Load the source road map.
    env = MapEnvironment()
    env._load_map(MAP_SHP_PATH)
    cache_dir = TRAJ_CACHE_DIR
    print("\n[System] Loading map file...")
    print(f"[System] Map shp: {MAP_SHP_PATH}")
    print(f"[System] Trajectory data dir: {TRAJ_DATA_DIR}")
    print(f"[System] Trajectory cache dir: {cache_dir}")
    map_wrapper = MapEnvWrapper(env=env, traj_folder=TRAJ_DATA_DIR, cache_dir=cache_dir)

    preprocess_snapshot_dir = os.path.join(OUTPUT_DIRS["preprocess"], "stage_shp")
    preprocess_snapshots = _build_preprocess_snapshot_paths(preprocess_snapshot_dir)
    resume_stage = _normalize_preprocess_stage_name(config.get("PREPROCESS_RESUME_FROM", "raw"))
    resume_stage_idx = _preprocess_stage_index(resume_stage)
    resume_shp_path = str(config.get("PREPROCESS_RESUME_SHP", "") or "").strip()
    resume_shp_path, resume_case_state_path = _resolve_resume_run_ref(resume_shp_path, resume_stage)
    if resume_case_state_path and os.path.exists(resume_case_state_path):
        print(f"[System] Resume run case state: {resume_case_state_path}")

    if resume_stage != "raw_loaded":
        source_path = None
        if resume_shp_path and os.path.exists(resume_shp_path):
            source_path = resume_shp_path
        elif os.path.exists(preprocess_snapshots.get(resume_stage, "")):
            source_path = preprocess_snapshots[resume_stage]

        if source_path:
            print(f"\n[System] Resume pre-processing from '{resume_stage}' -> {source_path}")
            env._load_map(source_path)
            resume_stage_idx = _preprocess_stage_index(resume_stage)
            env.save_map_to_file(preprocess_snapshots[resume_stage])
        else:
            print(f"\n[Warning] Resume stage '{resume_stage}' requested but snapshot not found. Run full pipeline.")
            resume_stage = "raw_loaded"
            resume_stage_idx = _preprocess_stage_index(resume_stage)
            env.save_map_to_file(preprocess_snapshots["raw_loaded"])
    else:
        env.save_map_to_file(preprocess_snapshots["raw_loaded"])

    # Preprocess noisy map fragments.
    if resume_stage_idx < _preprocess_stage_index("after_relocate"):
        print("\n[System] Running Pre-processing: Relocating Misaligned Short Fragments...")
        relocator_tool = RelocateMisalignedFragments(env=map_wrapper)
        relocate_result = relocator_tool.inference(config.get('RELOCATE_THRESH', '45'))
        _log.debug(relocate_result)
        try:
            relocate_result_obj = json.loads(relocate_result) if isinstance(relocate_result, str) else {}
        except Exception:
            relocate_result_obj = {}
        if isinstance(relocate_result_obj, dict) and relocate_result_obj.get("error"):
            print(f"[Warning] RelocateMisalignedFragments error: {relocate_result_obj.get('error')}")

        relocation_records = load_from_config("RELOCATED_FRAGMENT_RECORDS", [])
        unresolved_records = load_from_config("UNRESOLVED_FRAGMENT_RECORDS", [])
        visualize_relocation_overlay(
            env.vector_map.copy(),
            relocation_records,
            unresolved_records,
            os.path.join(OUTPUT_DIRS["preprocess"], "step0_relocation_overlay.png")
        )
        env.save_map_to_file(preprocess_snapshots["after_relocate"])
    else:
        print(f"\n[System] Skip RelocateMisalignedFragments (resume_stage={resume_stage})")

    if resume_stage_idx < _preprocess_stage_index("after_clean_isolated"):
        print("\n[System] Running Pre-processing: Cleaning Isolated Fragments...")
        gdf_before_clean = env.vector_map.copy()
        cleaner_tool = CleanIsolatedFragments(env=map_wrapper)
        clean_result = cleaner_tool.inference(config['CLEAN_THRESH'])
        clean_result_obj = {}
        try:
            clean_result_obj = json.loads(clean_result) if isinstance(clean_result, str) else {}
        except Exception:
            clean_result_obj = {}
        if isinstance(clean_result_obj, dict) and clean_result_obj.get("error"):
            print(f"[Warning] CleanIsolatedFragments error: {clean_result_obj.get('error')}")

        gdf_after = env.vector_map
        merged_groups_detail = clean_result_obj.get("merged_groups_detail", []) if isinstance(clean_result_obj, dict) else []
        print(
            "[Merge Visual] "
            f"groups={clean_result_obj.get('merged_dead_end_groups', 0) if isinstance(clean_result_obj, dict) else 0}, "
            f"nodes={clean_result_obj.get('merged_dead_end_nodes', 0) if isinstance(clean_result_obj, dict) else 0}, "
            f"updated_rows={clean_result_obj.get('merge_updated_rows', 0) if isinstance(clean_result_obj, dict) else 0}, "
            f"detail_count={len(merged_groups_detail)}"
        )
        visualize_merge_overlay(
            gdf_after.copy(),
            merged_groups_detail,
            os.path.join(OUTPUT_DIRS["preprocess"], "step0_merge_overlay.png")
        )
        visualize_cleaning_overlay(
            gdf_before_clean,
            gdf_after,
            os.path.join(OUTPUT_DIRS["preprocess"], "step0_cleaning_overlay.png")
        )
        env.save_map_to_file(preprocess_snapshots["after_clean_isolated"])
    else:
        print(f"\n[System] Skip CleanIsolatedFragments (resume_stage={resume_stage})")

    if resume_stage_idx < _preprocess_stage_index("after_micro"):
        print("\n[System] Running Pre-processing: Deletion-only Micro/Spur Fixed Point...")
        gdf_before_micro = env.vector_map.copy()
        micro_clean_tool = CleanMicroStructures(env=map_wrapper)
        try:
            max_delete_iters = int(config.get("PREPROCESS_DELETE_FIXPOINT_MAX_ITER", 3))
        except Exception:
            max_delete_iters = 3
        max_delete_iters = max(1, min(5, max_delete_iters))

        combined_micro_vis_records = {"removed_lines": [], "adjusted_lines": []}
        combined_micro_cycle_records = []
        fixed_point_records = []

        for delete_iter in range(1, max_delete_iters + 1):
            print(f"[System] Deletion-only cleanup iteration {delete_iter}/{max_delete_iters}: micro structures")
            micro_clean_result = micro_clean_tool.inference(config.get('MICRO_EDGE_LEN', '5'))
            _log.debug(micro_clean_result)
            try:
                micro_clean_result_obj = json.loads(micro_clean_result) if isinstance(micro_clean_result, str) else {}
            except Exception:
                micro_clean_result_obj = {}
            if isinstance(micro_clean_result_obj, dict) and micro_clean_result_obj.get("error"):
                print(f"[Warning] CleanMicroStructures error: {micro_clean_result_obj.get('error')}")
                break

            micro_vis_records = micro_clean_result_obj.get("vis_records", {})
            combined_micro_vis_records["removed_lines"].extend(micro_vis_records.get("removed_lines", []) or [])
            combined_micro_vis_records["adjusted_lines"].extend(micro_vis_records.get("adjusted_lines", []) or [])
            micro_cycle_records = micro_clean_result_obj.get("records", [])
            if isinstance(micro_cycle_records, list):
                combined_micro_cycle_records.extend(micro_cycle_records)
                if micro_cycle_records:
                    print(
                        f"[System] Micro-cycle records from iteration {delete_iter}: "
                        f"{len(micro_cycle_records)}"
                    )

            print(f"[System] Deletion-only cleanup iteration {delete_iter}/{max_delete_iters}: short spurs")
            spur_clean_result = map_wrapper.clean_map_noise(config['CLEAN_THRESH'], run_merge=False)
            _log.debug(json.dumps({
                "status": "success",
                "iteration": delete_iter,
                "removed_islands_count": spur_clean_result.get("removed_islands_count", 0),
                "removed_spurs_count": spur_clean_result.get("removed_spurs_count", 0),
                "removed_chain_spurs_count": spur_clean_result.get("removed_chain_spurs_count", 0),
                "total_edges_removed": spur_clean_result.get("total_edges_removed", 0),
            }, ensure_ascii=False))

            micro_removed = int(micro_clean_result_obj.get("pruned_cycle_edge_count", 0) or 0)
            micro_removed += int(micro_clean_result_obj.get("removed_row_count", 0) or 0)
            spur_removed = int(spur_clean_result.get("total_edges_removed", 0) or 0)
            fixed_point_records.append({
                "iteration": delete_iter,
                "micro_removed_edges": micro_removed,
                "spur_removed_edges": spur_removed,
            })
            if micro_removed <= 0 and spur_removed <= 0:
                print(f"[System] Deletion-only cleanup reached fixed point at iteration {delete_iter}.")
                break

        _log.debug(f"[System] Deletion-only fixed-point records: {json.dumps(fixed_point_records, ensure_ascii=False)}")
        print(f"[System] Combined micro-cycle records: {len(combined_micro_cycle_records)}")
        visualize_micro_clean_overlay(
            gdf_before_micro,
            combined_micro_vis_records,
            os.path.join(OUTPUT_DIRS["preprocess"], "step0_micro_overlay.png")
        )
        visualize_micro_cycle_cases(
            gdf_before_micro,
            combined_micro_cycle_records,
            os.path.join(OUTPUT_DIRS["preprocess"], "step0_micro_cycles")
        )
        visualize_cleaning_overlay(
            gdf_before_micro,
            env.vector_map,
            os.path.join(OUTPUT_DIRS["preprocess"], "step0_micro_before_after.png")
        )
        env.save_map_to_file(preprocess_snapshots["after_micro"])
    else:
        print(f"\n[System] Skip CleanMicroStructures (resume_stage={resume_stage})")

    if resume_stage_idx < _preprocess_stage_index("after_sidecar"):
        print("\n[System] Running Pre-processing: Pruning Sidecar Fragments...")
        gdf_before_sidecar = env.vector_map.copy()
        sidecar_tool = PruneSidecarFragments(env=map_wrapper)
        sidecar_result = sidecar_tool.inference(config.get('SIDECAR_MAX_LEN', '55'))
        _log.debug(sidecar_result)
        try:
            sidecar_result_obj = json.loads(sidecar_result) if isinstance(sidecar_result, str) else {}
        except Exception:
            sidecar_result_obj = {}
        if isinstance(sidecar_result_obj, dict) and sidecar_result_obj.get("error"):
            print(f"[Warning] PruneSidecarFragments error: {sidecar_result_obj.get('error')}")
        visualize_cleaning_overlay(
            gdf_before_sidecar,
            env.vector_map,
            os.path.join(OUTPUT_DIRS["preprocess"], "step0_sidecar_overlay.png")
        )
        env.save_map_to_file(preprocess_snapshots["after_sidecar"])
    else:
        print(f"\n[System] Skip PruneSidecarFragments (resume_stage={resume_stage})")
    print("  -> Preprocessing complete. Please check the highlighted removed road segments.")
    save_tool = SaveMap(map_wrapper)
    AFTER_CLEAN_SHP = os.path.join(OUTPUT_DIRS["preprocess"], "after_clean.shp")
    save_res = save_tool.inference(AFTER_CLEAN_SHP)
    save_to_config("CURRENT_AFTER_CLEAN_SHP", AFTER_CLEAN_SHP)
    print(save_res)

    # Init Agent
    tools = [
        AnalyzeClusterConnections(env=map_wrapper, vision_llm=vision_llm),
        GenerateFlowVirtualCandidates(env=map_wrapper),
    ]
    map_agent = TopoMapAgent(env=map_wrapper, llm=vision_llm, tools=tools, verbose=_log.isEnabledFor(logging.DEBUG))
    cluster_critic_agent = (
        ClusterCriticAgent(llm=vision_llm)
        if USE_CRITIC_STAGE else None
    )
    consolidator_tool = (
        None
        if USE_CRITIC_STAGE
        else ConsolidateClusterProposals(env=map_wrapper)
    )

    # Phase 1: scan all clusters and build the task list.
    # ====================================================================================================
    print("\n[Phase 1] Clustering nodes to generate task list...")
    # Fetch cluster IDs directly through the tool.
    node_tool = GetBaseNodes(env=map_wrapper)
    node_result_str = node_tool.inference("None")
    node_result = json.loads(node_result_str)
    if node_result.get("error"):
        raise RuntimeError(f"GetBaseNodes failed: {node_result.get('error')}")

    # Read the generated cluster IDs.
    # Sort cluster IDs for deterministic traversal (numeric ascending when possible).
    def _cluster_sort_key(x):
        try:
            return int(x)
        except Exception:
            return str(x)

    all_cluster_ids = sorted(node_result["cluster_ids"], key=_cluster_sort_key)
    filtered_cluster_ids, cluster_selection_desc = _select_cluster_ids_from_config(all_cluster_ids)
    print(f"Found {len(all_cluster_ids)} clusters total.")
    print(
        f"[Cluster Selection] TARGET_CIDS={load_from_config('TARGET_CIDS', None)!r} "
        f"-> {cluster_selection_desc}; processing {len(filtered_cluster_ids)} cluster(s)."
    )

    # Global strategy memory persists across clusters.
    global_strategy_memory = []

    # Iterate over clusters.
    for processed_idx, cid in enumerate(filtered_cluster_ids, start=1):
        print(f"\n{'=' * 15} Processing Cluster {cid} ({processed_idx}/{len(filtered_cluster_ids)}) {'=' * 15}")

        # Per-cluster temporary state.
        save_to_config('LATEST_ANALYSIS_LOG', [])
        save_to_config('LATEST_ANALYSIS_LOG_RAW', [])
        save_to_config('APPROVED_BASE_NODES', [])
        # Accumulate proposals accepted across trials for this cluster.
        accumulated_valid_proposals = []

        # SELF_CORRECTION uses only local memory; REFLEXION uses global memory.
        local_memory_for_prompt = []
        if exp_config.use_global_memory:
            local_memory_for_prompt = global_strategy_memory

        # Trial Loop
        for trial in range(exp_config.max_retries):
            print(f"\n--- Trial {trial + 1} / {exp_config.max_retries} ---")
            # Clear short-term agent memory to avoid coordinate leakage.
            if hasattr(map_agent, 'memory'):
                map_agent.memory.clear()

            # Run analysis agent.
            agent_final_output = "No output produced."
            print(f"[Agent] Running Analysis (Trial {trial + 1})...")
            try:
                result = map_agent.run_reflexion_trial(cid, global_strategy_memory)
                agent_final_output = result.get('output', "No output key found.")
            except Exception as e:
                import traceback
                print(f"[Warning] Agent execution warning: {e}")
                traceback.print_exc()
                agent_final_output = f"Agent crashed with error: {str(e)}"

            # Raw worker output is the common initial result. Exactly one branch
            # consumes it below: critic-only or deterministic postprocess-only.
            raw_runtime = load_from_config('LATEST_ANALYSIS_LOG_RAW', [])
            raw_proposals_for_cluster = []
            if isinstance(raw_runtime, list):
                raw_proposals_for_cluster = [
                    p for p in raw_runtime
                    if isinstance(p, dict) and str(p.get("cluster_id", cid)) == str(cid)
                ]
            if not raw_proposals_for_cluster:
                raw_history = load_from_config("CLUSTER_RAW_PROPOSALS", {})
                if isinstance(raw_history, dict):
                    raw_proposals_for_cluster = raw_history.get(str(cid), []) or []

            # No raw worker output means there is nothing for either postprocess
            # or the critic branch to review.
            if not raw_proposals_for_cluster:
                print(f"[System] No raw proposals generated for Cluster {cid}. Assuming optimization complete/skipped.")
                break

            if USE_CRITIC_STAGE:
                _prepare_critic_only_candidate_state(cid, raw_proposals_for_cluster)
                try:
                    save_cluster_consolidation_artifacts(
                        cid,
                        trial + 1,
                        OUTPUT_DIRS,
                        _get_active_after_clean_shp(),
                        CURRENT_MODE,
                        CURRENT_SET,
                        include_raw_final=False,
                        write_critic_output=False,
                        save_overview=True,
                    )
                except Exception as e:
                    print(f"[Warning] Failed to save critic input overview for cluster {cid}: {e}")

                print("[Cluster Critic] Reviewing raw worker proposals...")
                critic_review = cluster_critic_agent.review_cluster_solution(str(cid))
                review_result = critic_review["result"]
                critic_selected_proposals = critic_review["selected_proposals"]

                if critic_review["accepted"]:
                    print(
                        f"[Cluster Critic] {critic_review['verdict']}. "
                        f"Accepted {len(critic_selected_proposals)} proposal(s)."
                    )
                    if trial == 0:
                        append_to_config_list('MAP_AGENT_CONNECT_LIST', critic_selected_proposals)
                    existing_action_keys = {
                        p.get('suggested_action_input')
                        for p in accumulated_valid_proposals
                        if p.get('suggested_action_input')
                    }
                    newly_added = 0
                    for p in critic_selected_proposals:
                        action_key = p.get('suggested_action_input')
                        if action_key and action_key in existing_action_keys:
                            continue
                        accumulated_valid_proposals.append(p)
                        newly_added += 1
                        if action_key:
                            existing_action_keys.add(action_key)
                    print(f"   -> Locked in {newly_added} cluster-critic proposal(s).")
                    break

                message = critic_review["message"]
                print(f"[Cluster Critic] {critic_review['verdict']}. Retry requested: {message}")
                if trial < exp_config.max_retries - 1:
                    print("[Reflector] Analyzing cluster-level failure...")
                    trajectory_text = ""
                    steps = result.get('intermediate_steps', [])
                    if steps:
                        for action, observation in steps:
                            trajectory_text += f"\n[Thought]: {getattr(action, 'log', str(action))}\n"
                            trajectory_text += f"[Action]: {action.tool} (Input: {action.tool_input})\n"
                            trajectory_text += f"[Observation]: {observation}\n"
                    else:
                        trajectory_text = "[System] No intermediate steps found."
                    trajectory_text += f"\n[Final Answer]: {agent_final_output}\n"
                    trajectory_text += f"\n[Cluster Critic Result]: {json.dumps(review_result, ensure_ascii=False)}\n"
                    full_trajectory = f"--- INTERACTION LOG (CLUSTER CRITIC) ---\n{trajectory_text}"
                    new_rule = ReflexionManager(llm=vision_llm).generate_reflection(
                        cluster_id=cid,
                        error_msg=message,
                        trajectory=full_trajectory,
                        existing_memory=local_memory_for_prompt
                    )
                    print(f"Learned new rule: {new_rule}")
                    if exp_config.use_global_memory:
                        if new_rule not in global_strategy_memory:
                            global_strategy_memory.append(new_rule)
                    else:
                        if new_rule not in local_memory_for_prompt:
                            local_memory_for_prompt.append(new_rule)
                    save_to_config('GLOBAL_REFLEXION_RULES', local_memory_for_prompt)
                else:
                    print("[Warning] Maximum retries reached. Skipping this cluster.")
                continue

            # Deterministic postprocess branch. Critic is not run in this mode.
            try:
                consolidator_summary = consolidator_tool.inference(str(cid))
                _log.debug(f"[Cluster Consolidation] {consolidator_summary}")
                save_cluster_consolidation_artifacts(
                    cid,
                    trial + 1,
                    OUTPUT_DIRS,
                    _get_active_after_clean_shp(),
                    CURRENT_MODE,
                    CURRENT_SET,
                )
            except Exception as e:
                print(f"[Warning] Cluster consolidation warning: {e}")

            proposals = load_from_config('LATEST_ANALYSIS_LOG', [])
            if not proposals:
                print(
                    f"[Cluster Consolidation] Postprocess removed all "
                    f"{len(raw_proposals_for_cluster)} raw proposal(s)."
                )
                break

            print(
                f"[Cluster Consolidation] USE_CRITIC_STAGE=false; accepting "
                f"{len(proposals)} postprocessed proposal(s)."
            )
            if trial == 0:
                append_to_config_list('MAP_AGENT_CONNECT_LIST', proposals)
            existing_action_keys = {
                p.get('suggested_action_input')
                for p in accumulated_valid_proposals
                if p.get('suggested_action_input')
            }
            newly_added = 0
            for p in proposals:
                action_key = p.get('suggested_action_input')
                if action_key and action_key in existing_action_keys:
                    continue
                accumulated_valid_proposals.append(p)
                newly_added += 1
                if action_key:
                    existing_action_keys.add(action_key)
            print(f"   -> Locked in {newly_added} cluster-postprocessed proposal(s).")
            break

        # Clear temporary per-cluster analysis log.
        save_to_config('LATEST_ANALYSIS_LOG', [])
        # Persist accepted proposals for this cluster.
        if accumulated_valid_proposals:
            append_to_config_list('CRITIC_CONNECT_LIST', accumulated_valid_proposals)
            try:
                if USE_CRITIC_STAGE:
                    save_cluster_consolidation_artifacts(
                        cid,
                        trial + 1,
                        OUTPUT_DIRS,
                        _get_active_after_clean_shp(),
                        CURRENT_MODE,
                        CURRENT_SET,
                        critic_proposals=accumulated_valid_proposals,
                        include_raw_final=False,
                    )
            except Exception as e:
                print(f"[Warning] Failed to save critic-approved cluster artifacts for cluster {cid}: {e}")
            approval_label = "Cluster Critic approved" if USE_CRITIC_STAGE else "Cluster postprocess accepted"
            print(
                f"\n[System] Cluster {cid} Finished. "
                f"{approval_label} {len(accumulated_valid_proposals)} connections."
            )
        else:
            try:
                if USE_CRITIC_STAGE:
                    save_cluster_consolidation_artifacts(
                        cid,
                        trial + 1,
                        OUTPUT_DIRS,
                        _get_active_after_clean_shp(),
                        CURRENT_MODE,
                        CURRENT_SET,
                        critic_proposals=[],
                        include_raw_final=False,
                    )
            except Exception as e:
                print(f"[Warning] Failed to save empty critic-approved cluster artifacts for cluster {cid}: {e}")
            print(f"\n[System] Cluster {cid} Finished. No connections approved.")

        current_processed_count = processed_idx

        # Save periodic checkpoints.
        if current_processed_count % 10 == 0 or current_processed_count == len(all_cluster_ids):
            save_checkpoint_maps(
                current_processed_count,
                OUTPUT_DIRS,
                _get_active_after_clean_shp(),
            )
            save_and_visualize_checkpoint(
                current_processed_count,
                OUTPUT_DIRS,
                _get_active_after_clean_shp(),
                CURRENT_MODE,
            )

    # ------------------------------------------
    # 6. Phase 3: final save
    # ------------------------------------------
    print("=" * 50)

    print("\n[Generation] Building final comparison maps and visualizations...")
    final_artifacts = save_three_stage_map_artifacts(
        OUTPUT_DIRS["final"],
        _get_active_after_clean_shp(),
        title_suffix="",
        generate_png=True,
        traj_folder=TRAJ_DATA_DIR,
        cache_dir=cache_dir,
    )
    baseline_out_path = final_artifacts["baseline_shp"]
    cluster_out_path = final_artifacts["cluster_shp"]
    ours_out_path = final_artifacts["ours_shp"]
    # ----------------------------------------------------
    # Final output summary.
    # ----------------------------------------------------
    print("\nAll processing finished.")
    print(f"Baseline Map saved to: {baseline_out_path}")
    print(f"Cluster-Consolidated Map saved to: {cluster_out_path}")
    print(f"Optimized Map saved to: {ours_out_path}")

    print("\nExperiment comparison maps and visualizations are ready.")

    print("Now you can use GIS tools to calculate topology metrics (e.g., dangling nodes count) for comparison.")
