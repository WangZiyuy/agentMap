#!/usr/bin/env python3
"""Formal A2 + T1 evaluation. No model calls; imports/evaluation only in execute()."""
from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import importlib.metadata
import json
import math
import platform
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from types import MappingProxyType, SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_ID = "topomapagent-a2-t1-v1"
APLS = MappingProxyType(dict(seed=2026, max_snap_dist=10.0, max_nodes=1000,
    midpoint_node_threshold=500, linestring_delta=50.0, is_curved_eps=-1.0,
    min_path_length=10.0, weight="length", spatial_path_buffer=None,
    proposal_node_offset=10000000, allow_renaming=True))
TOPO = MappingProxyType(dict(nb_samples=1000, sample_interval=10.0,
    search_radius=200.0, seed=2026))


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(64 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def shp_files(path):
    """Hash the complete sidecar set, including optional spatial indexes."""
    files = sorted(p for p in path.parent.iterdir()
                   if p.is_file() and (p.stem.lower() == path.stem.lower()
                   or p.name.lower() == path.name.lower() + ".xml"))
    suffixes = {p.suffix.lower() for p in files}
    if not {".shp", ".shx", ".dbf", ".prj"}.issubset(suffixes):
        raise ValueError(f"Incomplete SHP (requires shp/shx/dbf/prj): {path}")
    return {str(p): sha256(p) for p in files}


def load_cases(manifest):
    data = json.loads(manifest.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict) or set(data) != {"cases"}:
        raise ValueError("Manifest must contain only 'cases'; parameter overrides forbidden")
    if not isinstance(data["cases"], list) or not data["cases"]:
        raise ValueError("cases must be a nonempty list")
    cases, ids, regions = [], set(), {}
    required = {"id", "region", "method", "prediction", "ground_truth", "bounds"}
    for raw in data["cases"]:
        if not isinstance(raw, dict) or set(raw) != required:
            raise ValueError(f"Each case must contain exactly {sorted(required)}")
        for k in ("id", "region", "method", "prediction", "ground_truth"):
            if not isinstance(raw[k], str) or not raw[k].strip():
                raise ValueError(f"Nonempty string required: {k}")
        if raw["id"] in ids:
            raise ValueError(f"Duplicate case id: {raw['id']}")
        ids.add(raw["id"])
        b = raw["bounds"]
        if not isinstance(b, list) or len(b) != 4 or any(
            isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
            for v in b):
            raise ValueError("bounds must be four finite numbers: min_lat,min_lon,max_lat,max_lon")
        if not (-90 <= b[0] < b[2] <= 90 and -180 <= b[1] < b[3] <= 180):
            raise ValueError("Invalid geographic bounds")
        case = dict(raw)
        for k in ("prediction", "ground_truth"):
            p = (manifest.parent / raw[k]).resolve()
            if p.suffix.lower() != ".shp" or not p.is_file():
                raise ValueError(f"Existing SHP required: {p}")
            case[k] = str(p)
            case[k + "_files"] = shp_files(p)
        region_input = (case["ground_truth"], tuple(b))
        if raw["region"] in regions and regions[raw["region"]] != region_input:
            raise ValueError("Cases in one region must use the same GT path and bounds")
        regions[raw["region"]] = region_input
        cases.append(case)
    return cases


def source_hashes():
    paths = [Path(__file__), ROOT / "metrics/evaluate_apls_fixed.py",
             ROOT / "metrics/evaluate_apls_baseline.py", ROOT / "metrics/topo_f1.py"]
    for folder in (ROOT / "metrics/APLS", ROOT / "tptk"):
        paths.extend(folder.rglob("*.py"))
    return {str(p.relative_to(ROOT)): sha256(p) for p in sorted(set(paths))}


def write_json(path, value):
    # Exclusive creation: even per-case files cannot silently overwrite history.
    with path.open("x", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)


def check_geometry(path):
    import geopandas as gpd
    frame = gpd.read_file(path)
    if frame.crs is None or frame.crs.to_epsg() != 4326:
        raise ValueError(f"EPSG:4326 required; no implicit CRS conversion: {path}")
    if frame.empty or any(g is None or g.is_empty or not g.is_valid
                          or g.geom_type not in ("LineString", "MultiLineString")
                          for g in frame.geometry):
        raise ValueError(f"Nonempty, valid line geometries required: {path}")


def checked_score(value):
    value = float(value)
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f"Invalid metric score: {value}")
    return value


def score_case(case, work):
    # Deliberately no parser-cache monkeypatch, custom window pool, or model import.
    from metrics.evaluate_apls_fixed import evaluate_pair_fixed
    from metrics.topo_f1 import cal_topological_metrics
    from tptk.common.road_network import load_rn_shp
    from tptk.common.mbr import MBR

    result = {"id": case["id"], "region": case["region"], "method": case["method"],
              "status": "ok", "apls": None, "topo_f1": None, "errors": []}
    try:
        for key in ("ground_truth", "prediction"):
            if shp_files(Path(case[key])) != case[key + "_files"]:
                raise ValueError(f"Input changed after manifest validation: {key}")
            check_geometry(case[key])
    except Exception as exc:
        result.update(status="failed", errors=[{"stage": "input", "message": str(exc)}])
        return result
    gt, pred = Path(case["ground_truth"]), Path(case["prediction"])
    try:
        args = SimpleNamespace(**dict(APLS), temp_root=work / "apls_temp",
                               keep_temp=True, verbose_apls=False)
        a = evaluate_pair_fixed(gt, pred, tuple(case["bounds"]), "case", args)
        result["apls"] = checked_score(a.apls)
        result["apls_details"] = asdict(a)
    except Exception as exc:
        result["errors"].append({"stage": "apls", "message": str(exc)})
    try:
        # T1 sees the original full networks and an explicit MBR, as in the
        # native historical wrapper. Do NOT preclip into a different network.
        t = cal_topological_metrics(**dict(TOPO), mbr=MBR(*case["bounds"]),
            pred_rn=load_rn_shp(str(pred), is_directed=False),
            gt_rn=load_rn_shp(str(gt), is_directed=False), return_details=True,
            write_images=False, image_output_dir=str(work / "unused_images"))
        result["topo_details"] = t
        allowed = {"ok_common_sampling_all_samples_zero_overlap_as_zero",
                   "no_common_non_empty_grid_counted_zero"}
        if t.get("status") not in allowed or (t["status"].startswith("ok_")
                                               and t.get("invalid_samples", 0)):
            raise ValueError("Unexpected TOPO status or non-finite windows; see topo_details")
        result["topo_f1"] = checked_score(t["f1"])
    except Exception as exc:
        result["errors"].append({"stage": "topo", "message": str(exc)})
    if any(shp_files(Path(case[k])) != case[k + "_files"] for k in ("ground_truth", "prediction")):
        result["errors"].append({"stage": "input", "message": "Input changed during evaluation"})
    if result["errors"]:
        result["status"] = "failed"
    return result


def execute(manifest, output):
    manifest = manifest.resolve()
    manifest_hash = sha256(manifest)
    cases = load_cases(manifest)
    if sha256(manifest) != manifest_hash:
        raise ValueError("Manifest changed while reading")
    sources = source_hashes()
    versions = {}
    for name in ("numpy", "networkx", "geopandas", "shapely", "pandas", "scipy", "rtree", "opencv-python", "pyproj"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = "not installed under this distribution name"
    output.mkdir(parents=True, exist_ok=False)
    protocol = dict(protocol_id=PROTOCOL_ID, started_utc=datetime.now(timezone.utc).isoformat(),
        manifest=str(manifest), manifest_sha256=manifest_hash, cases=cases,
        apls=dict(APLS), topo=dict(TOPO), directed=False,
        topo_score_field="f1", topo_aggregation="mean per-window F1; zero overlap retained",
        topo_sampling="sorted GT intersect prediction occupied cells; seeded sampling with replacement per case",
        input_crs="EPSG:4326 required", apls_roi="A2 internal geometry intersection",
        topo_roi="original full network loaded; MBR passed to T1; no external preclip",
        concurrency=1, source_hashes=sources, python=platform.python_version(), packages=versions)
    write_json(output / "protocol.json", protocol)
    rows = []
    for i, case in enumerate(cases, 1):
        work = output / f"case_{i:04d}"
        work.mkdir()
        with (work / "evaluation.log").open("x", encoding="utf-8") as log:
            with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                try:
                    result = score_case(case, work)
                except Exception as exc:
                    result = dict(id=case["id"], region=case["region"], method=case["method"],
                        status="failed", apls=None, topo_f1=None,
                        errors=[{"stage": "runtime", "message": str(exc)}])
        write_json(work / "result.json", result)
        rows.append({k: result[k] for k in ("id", "region", "method", "status", "apls", "topo_f1")})
    stable = source_hashes() == sources
    with (output / "summary.csv").open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "region", "method", "status", "apls", "topo_f1"])
        writer.writeheader()
        writer.writerows(rows)
    write_json(output / "completion.json", dict(finished_utc=datetime.now(timezone.utc).isoformat(),
        status="ok" if stable and all(r["status"] == "ok" for r in rows) else "failed",
        source_hashes_unchanged=stable, cases=len(rows)))
    return 0 if stable and all(r["status"] == "ok" for r in rows) else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True, help="Explicit case manifest; paths relative to its directory")
    parser.add_argument("--output-dir", type=Path, required=True, help="New directory only; existing paths are refused")
    args = parser.parse_args(argv)
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    return execute(args.manifest, args.output_dir.resolve())


if __name__ == "__main__":
    raise SystemExit(main())
