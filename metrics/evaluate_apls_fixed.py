#!/usr/bin/env python3
"""APLS evaluator with disjoint GT/proposal node namespaces.

This file intentionally does not modify metrics/APLS/apls.py. The fix is
applied at the call boundary: proposal graph node ids are shifted into a
separate numeric namespace before the original APLS graph-matching code inserts
GT control points. This prevents GT node ids from colliding with native
proposal node ids.
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import networkx as nx
import numpy as np

WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from metrics.evaluate_apls_baseline import (  # noqa: E402
    APLSResult,
    _graph_total_len,
    _repo_path,
    _safe_apls_root,
    _write_geojson_pair,
    apls_impl,
)


PROP_NODE_OFFSET = 10_000_000


def relabel_proposal_graph(G_p_init: nx.Graph, offset: int = PROP_NODE_OFFSET) -> nx.Graph:
    """Move proposal node ids into a numeric namespace disjoint from GT ids."""

    mapping = {node: offset + idx for idx, node in enumerate(G_p_init.nodes())}
    G_p = nx.relabel_nodes(G_p_init, mapping, copy=True)
    for node, data in G_p.nodes(data=True):
        data["osmid"] = node
    return G_p


def compute_apls_from_graphs_fixed(G_gt_init, G_p_init, args: argparse.Namespace) -> APLSResult:
    """Compute APLS after shifting proposal node ids away from GT ids."""

    G_p_shifted = relabel_proposal_graph(G_p_init, offset=args.proposal_node_offset)
    if len(G_gt_init.nodes()) < args.midpoint_node_threshold:
        mode = "full_midpoints_fixed_namespace"
        graph_tuple = apls_impl.make_graphs(
            G_gt_init,
            G_p_shifted,
            weight=args.weight,
            linestring_delta=args.linestring_delta,
            is_curved_eps=args.is_curved_eps,
            max_snap_dist=args.max_snap_dist,
            allow_renaming=args.allow_renaming,
            verbose=args.verbose_apls,
            super_verbose=False,
        )
    else:
        mode = "large_graph_sampled_fixed_namespace"
        graph_tuple = apls_impl.make_graphs_yuge(
            G_gt_init,
            G_p_shifted,
            weight=args.weight,
            max_nodes=args.max_nodes,
            max_snap_dist=args.max_snap_dist,
            allow_renaming=args.allow_renaming,
            verbose=args.verbose_apls,
            super_verbose=False,
        )

    (
        G_gt_cp,
        G_p_cp,
        G_gt_cp_prime,
        G_p_cp_prime,
        control_points_gt,
        control_points_prop,
        all_pairs_lengths_gt_native,
        all_pairs_lengths_prop_native,
        all_pairs_lengths_gt_prime,
        all_pairs_lengths_prop_prime,
    ) = graph_tuple

    apls_score, gt_onto_prop, prop_onto_gt = apls_impl.compute_apls_metric(
        all_pairs_lengths_gt_native,
        all_pairs_lengths_prop_native,
        all_pairs_lengths_gt_prime,
        all_pairs_lengths_prop_prime,
        control_points_gt,
        control_points_prop,
        min_path_length=args.min_path_length,
        G_gt_native=G_gt_cp,
        G_prop_native=G_p_cp,
        G_gt_prime=G_gt_cp_prime,
        G_prop_prime=G_p_cp_prime,
        weight=args.weight,
        spatial_path_buffer=args.spatial_path_buffer,
        verbose=args.verbose_apls,
        res_dir="",
    )
    return APLSResult(
        apls=float(apls_score),
        apls_gt_onto_prop=float(gt_onto_prop),
        apls_prop_onto_gt=float(prop_onto_gt),
        gt_nodes=len(G_gt_init.nodes()),
        gt_edges=len(G_gt_init.edges()),
        pred_nodes=len(G_p_init.nodes()),
        pred_edges=len(G_p_init.edges()),
        gt_control_points=len(control_points_gt),
        pred_control_points=len(control_points_prop),
        gt_cp_nodes=len(G_gt_cp.nodes()),
        pred_cp_nodes=len(G_p_cp.nodes()),
        gt_total_len_m=_graph_total_len(G_gt_init),
        pred_total_len_m=_graph_total_len(G_p_init),
        mode=mode,
    )


def evaluate_pair_fixed(gt_shp: Path, pred_shp: Path, bounds, method_name: str, args) -> APLSResult:
    random.seed(args.seed)
    np.random.seed(args.seed)

    root = _safe_apls_root(method_name)
    work_dir = args.temp_root.resolve() / f"apls_fixed_{root}"
    if work_dir.exists():
        import shutil

        shutil.rmtree(work_dir, ignore_errors=True)
    work_dir.mkdir(parents=True, exist_ok=False)

    try:
        gt_dir, pred_dir = _write_geojson_pair(gt_shp, pred_shp, bounds, work_dir, root)
        import contextlib
        import io

        stdout_cm = contextlib.nullcontext() if args.verbose_apls else contextlib.redirect_stdout(io.StringIO())
        with stdout_cm:
            gt_list, gp_list, _root_list, _im_loc_list = apls_impl.gather_files(
                test_method="gt_json_prop_json",
                truth_dir=str(gt_dir),
                prop_dir=str(pred_dir),
                max_files=1,
                use_pix_coords=False,
                verbose=args.verbose_apls,
                super_verbose=False,
            )
            if not gt_list or not gp_list:
                raise ValueError("APLS failed to build GT/pred graphs from temporary GeoJSON.")
            return compute_apls_from_graphs_fixed(gt_list[0], gp_list[0], args)
    finally:
        if args.keep_temp:
            print(f"  [Temp] kept {_repo_path(work_dir)}")
        else:
            import shutil

            shutil.rmtree(work_dir, ignore_errors=True)
