import os
import json
from pathlib import Path, PureWindowsPath

import yaml


DEFAULT_CONFIG_PATH = Path(__file__).parent / "./config.yaml"
PROJECT_ROOT = Path(__file__).resolve().parents[1]
_REQUIRED_ROOT_KEYS = ("CURRENT_MODE", "CURRENT_SET")
_REQUIRED_PROVIDER_SUBKEYS = ("API_BASE", "API_KEY", "MODEL")
_CONFIG_GUARD_ENV_BYPASS = "ALLOW_CONFIG_GUARD_BYPASS"
_CONFIG_PROFILE_ENV = "TOPOMAP_CONFIG_PROFILE"
_CASE_STATE_PATH_ENV = "TOPOMAP_CASE_STATE_PATH"
_RUNTIME_STATE_PATH_ENV = "TOPOMAP_RUNTIME_STATE_PATH"

_CASE_STATE_KEYS = {
    "BASENODES_CLUSTER",
    "BASE_NODE_RECORDS",
    "BASE_NODES_RESULT",
    "BASE_NODES_DEAD_END",
    "BASE_NODES_NEAR_MISS",
    "BASE_NODES_FLOW_BREAK",
    "RELOCATED_FRAGMENT_RECORDS",
    "UNRESOLVED_FRAGMENT_RECORDS",
    "SIDECAR_PRUNE_RECORDS",
    "PRUNED_SIDECAR_RECORDS",
    "LAST_GEOMETRY_REFINEMENT",
}

_RUNTIME_STATE_KEYS = {
    "EXP_OUTPUT_DIR",
    "EXP_OUTPUT_DIRS",
    "CURRENT_RUN_LOG_PATH",
    "CURRENT_AFTER_CLEAN_SHP",
    "MAP_AGENT_CONNECT_LIST",
    "CRITIC_CONNECT_LIST",
    "APPROVED_BASE_NODES",
    "REJECTED_CONNECTIONS",
    "LATEST_ANALYSIS_LOG",
    "LATEST_ANALYSIS_LOG_RAW",
    "LATEST_ANALYSIS_NODE_VIS_LOG",
    "CLUSTER_RAW_PROPOSALS",
    "CLUSTER_FINAL_PROPOSALS",
    "CLUSTER_SUPPRESSED_PROPOSALS",
    "CLUSTER_CRITIC_RESULTS",
    "CLUSTER_CONSOLIDATION_SUMMARY",
    "CLUSTER_CRITIC_RUNTIME_BUNDLE_CURRENT",
    "CRITIC_RUNTIME_PROPOSALS_CURRENT",
    "CURRENT_CLUSTER_CRITIC_RUNTIME_KEY",
    "CURRENT_CLUSTER_CRITIC_RUNTIME_CLUSTER_ID",
    "CURRENT_CRITIC_RUNTIME_KEY",
    "CURRENT_CRITIC_RUNTIME_CLUSTER_ID",
    "GLOBAL_REFLEXION_RULES",
    "LAST_FLOW_VIRTUAL_CANDIDATES",
    "CONNETCT_LIST",
}

_CASE_SECTION_BY_KEY = {
    "BASENODES_CLUSTER": "base_nodes",
    "BASE_NODE_RECORDS": "base_nodes",
    "BASE_NODES_RESULT": "base_nodes",
    "BASE_NODES_DEAD_END": "base_nodes",
    "BASE_NODES_NEAR_MISS": "base_nodes",
    "BASE_NODES_FLOW_BREAK": "base_nodes",
    "RELOCATED_FRAGMENT_RECORDS": "preprocess_records",
    "UNRESOLVED_FRAGMENT_RECORDS": "preprocess_records",
    "SIDECAR_PRUNE_RECORDS": "preprocess_records",
    "PRUNED_SIDECAR_RECORDS": "preprocess_records",
    "LAST_GEOMETRY_REFINEMENT": "preprocess_records",
}


def coords_to_key(coords):
    """Format a longitude-latitude pair as a stable key with six decimal places."""
    return f"{float(coords[0]):.6f},{float(coords[1]):.6f}"


def _normalize_for_yaml(value):
    """
    Normalize non-safe Python containers into YAML-safe containers.
    Prevents `!!python/tuple` tags from being written to config.
    """
    if isinstance(value, tuple):
        return [_normalize_for_yaml(v) for v in value]
    if isinstance(value, list):
        return [_normalize_for_yaml(v) for v in value]
    if isinstance(value, dict):
        return {k: _normalize_for_yaml(v) for k, v in value.items()}
    if isinstance(value, set):
        return [_normalize_for_yaml(v) for v in value]

    # numpy scalar compatibility without importing numpy here
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            pass

    return value


def _json_key(key):
    return str(key).lower()


def _resolve_state_path(path_value):
    text = str(path_value or "").strip().strip("\"'")
    if not text:
        return PROJECT_ROOT
    win_path = PureWindowsPath(text)
    if win_path.root and not win_path.drive:
        parts = [part for part in win_path.parts if part not in {win_path.root, "\\"}]
        if PROJECT_ROOT.name in parts:
            root_idx = parts.index(PROJECT_ROOT.name)
            return PROJECT_ROOT.joinpath(*parts[root_idx + 1:])
        drive = PureWindowsPath(str(PROJECT_ROOT)).drive
        if drive:
            return Path(str(PureWindowsPath(drive + win_path.root).joinpath(*parts)))
    path = Path(text)
    return path if path.is_absolute() else PROJECT_ROOT / path


def _safe_name(value):
    text = str(value or "default").strip()
    safe = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in text)
    return safe.strip("_") or "default"


def _case_state_path(config):
    env_path = str(os.getenv(_CASE_STATE_PATH_ENV, "") or "").strip()
    if env_path:
        return _resolve_state_path(env_path)
    current_set = _safe_name(config.get("CURRENT_SET", "default"))
    return PROJECT_ROOT / "topomap_environment" / "cache" / "case_state" / current_set / "case_state.json"


def _runtime_state_path(config):
    runtime_env_path = str(os.getenv(_RUNTIME_STATE_PATH_ENV, "") or "").strip()
    if runtime_env_path:
        return _resolve_state_path(runtime_env_path)
    configured = str(config.get("RUNTIME_STATE_PATH", "") or "").strip()
    if configured:
        return _resolve_state_path(configured)
    exp_output_dir = str(config.get("EXP_OUTPUT_DIR", "") or "").strip()
    if exp_output_dir:
        return _resolve_state_path(Path(exp_output_dir) / "runtime_state.json")
    return PROJECT_ROOT / "topomap_environment" / "output" / "runtime_state.json"


def _load_json(path):
    if not path.exists():
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f) or {}
    except Exception as e:
        print(f"Error loading state JSON {path}: {e}")
        return {}


def _apply_config_profile(config):
    if not isinstance(config, dict):
        return config
    profile_name = str(os.getenv(_CONFIG_PROFILE_ENV, "") or "").strip()
    if not profile_name:
        return config
    profile = config.get(profile_name)
    if not isinstance(profile, dict):
        return config
    merged = dict(config)
    merged.update(profile)
    for isolated_key in ("CASE_STATE_PATH", "RUNTIME_STATE_PATH"):
        merged.pop(isolated_key, None)
    merged["__ACTIVE_CONFIG_PROFILE"] = profile_name
    return merged


def _dump_json(data, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(_normalize_for_yaml(data), f, ensure_ascii=False, indent=2)


def _state_target_for_key(key):
    key = str(key)
    if (
        key.startswith("__")
        or key.startswith("CRITIC_RUNTIME_PROPOSALS_")
        or key.startswith("CLUSTER_CRITIC_RUNTIME_")
    ):
        return "runtime"
    if key in _CASE_STATE_KEYS:
        return "case"
    if key in _RUNTIME_STATE_KEYS:
        return "runtime"
    return None


def _ensure_case_meta(state, config):
    state.setdefault("meta", {})
    state["meta"].setdefault("schema_version", 1)
    state["meta"].setdefault("current_set", config.get("CURRENT_SET"))
    state["meta"].setdefault("map_shp_path", config.get("ITERATIVE_INPUT_SHP") or config.get("MAP_SHP_PATH"))
    rs_img = config.get("RS_IMG") if isinstance(config.get("RS_IMG"), dict) else {}
    state["meta"].setdefault("global_bound", rs_img.get("global_bound"))
    state.setdefault("base_nodes", {})
    state.setdefault("preprocess_records", {})
    return state


def _state_get(config, key, default_value=None):
    target = _state_target_for_key(key)
    if target == "case":
        state = _load_json(_case_state_path(config))
        section = _CASE_SECTION_BY_KEY.get(key, "base_nodes")
        return state.get(section, {}).get(_json_key(key), default_value)
    if target == "runtime":
        state = _load_json(_runtime_state_path(config))
        return state.get("runtime", {}).get(_json_key(key), default_value)
    return default_value


def _state_set(config, key, value):
    target = _state_target_for_key(key)
    if target == "case":
        path = _case_state_path(config)
        state = _ensure_case_meta(_load_json(path), config)
        section = _CASE_SECTION_BY_KEY.get(key, "base_nodes")
        state.setdefault(section, {})[_json_key(key)] = _normalize_for_yaml(value)
        _dump_json(state, path)
        return True
    if target == "runtime":
        path = _runtime_state_path(config)
        state = _load_json(path)
        state.setdefault("meta", {}).setdefault("schema_version", 1)
        state.setdefault("runtime", {})[_json_key(key)] = _normalize_for_yaml(value)
        _dump_json(state, path)
        return True
    return False


def _state_delete(config, key):
    target = _state_target_for_key(key)
    if target == "case":
        path = _case_state_path(config)
        state = _load_json(path)
        section = _CASE_SECTION_BY_KEY.get(key, "base_nodes")
        existed = _json_key(key) in state.get(section, {})
        if existed:
            del state[section][_json_key(key)]
            _dump_json(state, path)
        return existed
    if target == "runtime":
        path = _runtime_state_path(config)
        state = _load_json(path)
        existed = _json_key(key) in state.get("runtime", {})
        if existed:
            del state["runtime"][_json_key(key)]
            _dump_json(state, path)
        return existed
    return False


def _merge_state_into_config(config):
    merged = dict(config)
    case_state = _load_json(_case_state_path(config))
    for section in ("base_nodes", "preprocess_records"):
        for json_key, value in (case_state.get(section, {}) or {}).items():
            original_key = next((k for k in _CASE_STATE_KEYS if _json_key(k) == json_key), json_key.upper())
            merged[original_key] = value
    runtime_state = _load_json(_runtime_state_path(config))
    for json_key, value in (runtime_state.get("runtime", {}) or {}).items():
        original_key = next((k for k in _RUNTIME_STATE_KEYS if _json_key(k) == json_key), json_key.upper())
        merged[original_key] = value
    return merged


def _dump_config(config, config_path):
    normalized = _normalize_for_yaml(config)
    with open(config_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(
            normalized,
            f,
            allow_unicode=True,
            default_flow_style=False,
            sort_keys=False,
        )


def _contains_provider_block(config):
    for value in config.values():
        if not isinstance(value, dict):
            continue
        if all(value.get(k) for k in _REQUIRED_PROVIDER_SUBKEYS):
            return True
    return False


def _validate_config_integrity(config):
    if not isinstance(config, dict) or not config:
        return False, "config is empty or not a dict"

    missing_roots = [k for k in _REQUIRED_ROOT_KEYS if k not in config]
    if missing_roots:
        return False, f"missing required root keys: {missing_roots}"

    if not _contains_provider_block(config):
        return False, "no provider block with API_BASE/API_KEY/MODEL found"

    return True, ""


def _load_config(config_path):
    """Read a YAML mapping without modifying the source file."""
    try:
        with open(config_path, "r", encoding="utf-8-sig") as stream:
            config = yaml.safe_load(stream)
    except FileNotFoundError:
        return {}
    except (yaml.YAMLError, UnicodeDecodeError) as exc:
        # Parser diagnostics may include a line of the user's private configuration.
        mark = getattr(exc, "problem_mark", None)
        location = f" at line {mark.line + 1}" if mark is not None else ""
        raise ValueError(f"Invalid YAML in {config_path}{location}. Use plain UTF-8 YAML without Python tags.") from None
    if config is None:
        return {}
    if not isinstance(config, dict):
        raise ValueError(f"Expected a YAML mapping in {config_path}.")
    return config


def read_config(include_state=True):
    config = _apply_config_profile(_load_config(DEFAULT_CONFIG_PATH))
    return _merge_state_into_config(config) if include_state else config


def save_to_config(key, value, config_path=DEFAULT_CONFIG_PATH, force=False):
    """Write a value to the appropriate run state or configuration file."""
    raw_config = _load_config(config_path)
    config = _apply_config_profile(raw_config)
    guard_target = Path(config_path).name.lower() == "config.yaml"
    if guard_target and _state_set(config, key, value):
        return
    bypass_guard = str(os.getenv(_CONFIG_GUARD_ENV_BYPASS, "")).strip() == "1"

    if guard_target and (not force) and (not bypass_guard):
        ok, reason = _validate_config_integrity(config)
        if not ok:
            raise RuntimeError(
                "Refusing to write config because integrity guard failed: "
                f"{reason}. "
                "Restore config from backup first, or set ALLOW_CONFIG_GUARD_BYPASS=1 temporarily."
            )
    raw_config[key] = _normalize_for_yaml(value)

    try:
        _dump_config(raw_config, config_path)
    except Exception as e:
        print(f"Error: Failed to save to config: {e}")
        raise e


def load_from_config(key, default_value=None, config_path=DEFAULT_CONFIG_PATH):
    """Read a setting, preferring the current run state when available."""
    raw_config = _load_config(config_path)
    try:
        config = _apply_config_profile(raw_config)
        guard_target = Path(config_path).name.lower() == "config.yaml"
        if guard_target:
            state_value = _state_get(config, key, None)
            if state_value is not None:
                return state_value
        return config.get(key, default_value)
    except Exception as e:
        print(f"Error loading config: {e}")
        return default_value


_FALSE_CONFIG_VALUES = {"0", "false", "no", "off", "disable", "disabled"}
_NAIVE_TRAJ_MODES = {
    "naive",
    "t_naive",
    "traj_naive",
    "trajectory_naive",
    "heatmap",
    "heatmap_only",
    "visual",
    "visual_only",
    "raw",
    "raw_heatmap",
    "density",
    "density_only",
}
_FLOW_TRAJ_MODES = {
    "flow",
    "t_flow",
    "traj_flow",
    "trajectory_flow",
    "cluster",
    "clustered",
    "clustered_flow",
    "directional",
    "directional_flow",
}


def _config_enabled(value, default=True):
    if value is None:
        return bool(default)
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    return str(value).strip().lower() not in _FALSE_CONFIG_VALUES


def get_traj_usage_mode(config=None):
    """
    Return one of:
    - "none": trajectory evidence disabled.
    - "naive": use only the pre-rendered trajectory heatmap as visual context.
    - "flow": use clustered directional trajectory-flow evidence.

    `use_traj=false` always wins over TRAJ_USAGE_MODE.
    """
    if config is None:
        config = read_config()
    if not isinstance(config, dict):
        config = {}

    if not _config_enabled(config.get("use_traj", True), default=True):
        return "none"

    raw_mode = (
        os.getenv("TOPOMAP_TRAJ_USAGE_MODE")
        or config.get("TRAJ_USAGE_MODE")
        or config.get("traj_usage_mode")
        or "flow"
    )
    mode = str(raw_mode).strip().lower().replace("-", "_")
    if mode in _FALSE_CONFIG_VALUES or mode == "none":
        return "none"
    if mode in _NAIVE_TRAJ_MODES:
        return "naive"
    if mode in _FLOW_TRAJ_MODES:
        return "flow"
    return "flow"


def is_traj_visual_enabled(config=None):
    return get_traj_usage_mode(config) in {"naive", "flow"}


def is_traj_flow_enabled(config=None):
    return get_traj_usage_mode(config) == "flow"


def is_flow_virtual_candidate_enabled(config=None):
    if config is None:
        config = read_config()
    if not isinstance(config, dict):
        config = {}
    if not is_traj_flow_enabled(config):
        return False

    raw_value = os.getenv("TOPOMAP_ENABLE_FLOW_VIRTUAL_CANDIDATE")
    if raw_value is None:
        if "ENABLE_FLOW_VIRTUAL_CANDIDATE" in config:
            raw_value = config.get("ENABLE_FLOW_VIRTUAL_CANDIDATE")
        else:
            raw_value = config.get("ENABLE_FLOW_VIRTUAL_CANDIDATES")
    return _config_enabled(raw_value, default=True)


def delete_from_config(key, config_path=DEFAULT_CONFIG_PATH, force=False):
    """Delete one key from config.yaml safely."""
    raw_config = _load_config(config_path)
    config = _apply_config_profile(raw_config)
    guard_target = Path(config_path).name.lower() == "config.yaml"
    if guard_target and _state_delete(config, key):
        return True
    bypass_guard = str(os.getenv(_CONFIG_GUARD_ENV_BYPASS, "")).strip() == "1"

    if guard_target and (not force) and (not bypass_guard):
        ok, reason = _validate_config_integrity(config)
        if not ok:
            raise RuntimeError(
                "Refusing to modify config because integrity guard failed: "
                f"{reason}. "
                "Restore config from backup first, or set ALLOW_CONFIG_GUARD_BYPASS=1 temporarily."
            )

    if key not in raw_config:
        return False

    del raw_config[key]
    _dump_config(raw_config, config_path)
    return True
