import os
from tptk.common.mbr import MBR
from tptk.common.grid import Grid
from tptk.common.spatial_func import LAT_PER_METER, LNG_PER_METER
import random
import numpy as np
import cv2
from shapely.geometry import GeometryCollection, LineString, MultiLineString, box


def cal_geometry_metrics(pred, gt):
    tp = np.sum(pred * gt)
    fn = np.sum((pred == 0) * (gt == 1))
    fp = np.sum((pred == 1) * (gt == 0))
    precision = tp / (tp + fp) if tp + fp > 0 else 0.0
    recall = tp / (tp + fn) if tp + fn > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
    return precision, recall, f1


def cal_f1_from_precision_recall(precision, recall):
    return 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0


def cal_topological_metrics(
        nb_samples,
        mbr,
        sample_interval,
        search_radius,
        pred_rn,
        gt_rn,
        seed=None,
        return_details=False,
        write_images=True,
        image_output_dir='./test',
):
    row_span = sample_interval * LAT_PER_METER
    col_span = sample_interval * LNG_PER_METER
    row_num = int((mbr.max_lat - mbr.min_lat) / row_span)
    col_num = int((mbr.max_lng - mbr.min_lng) / col_span)
    sample_region_delta_row = search_radius * 2 * LAT_PER_METER
    sample_region_delta_col = search_radius * 2 * LNG_PER_METER
    print('{}x{}'.format(row_num, col_num))
    coarse_grid_idx = Grid(mbr, row_num, col_num)
    gt_non_empty_grid = set(get_non_empty_grid(gt_rn, coarse_grid_idx).keys())
    pred_non_empty_grid = set(get_non_empty_grid(pred_rn, coarse_grid_idx).keys())
    common_non_empty_grid = gt_non_empty_grid.intersection(pred_non_empty_grid)
    non_empty_grids = sorted(common_non_empty_grid)
    if len(non_empty_grids) == 0:
        if return_details:
            return {
                "precision": 0.0,
                "recall": 0.0,
                "f1": 0.0,
                "topo_f1_from_avg_pr": 0.0,
                "evaluated_samples": 0,
                "valid_samples": 0,
                "invalid_samples": nb_samples,
                "zero_overlap_samples": 0,
                "candidate_cells": 0,
                "gt_candidate_cells": len(gt_non_empty_grid),
                "pred_candidate_cells": len(pred_non_empty_grid),
                "common_candidate_cells": 0,
                "status": "no_common_non_empty_grid_counted_zero",
            }
        return 0.0, 0.0, 0.0

    rng = random.Random(seed) if seed is not None else random
    precision_all = 0.0
    recall_all = 0.0
    f1_all = 0.0
    zero_overlap_cnt = 0
    nan_cnt = 0
    for i in range(nb_samples):
        start_grid = rng.choice(non_empty_grids)
        start_pt = coarse_grid_idx.get_mbr_by_matrix_idx(start_grid[0], start_grid[1]).center()
        sample_region_grid_idx = get_sample_region_grid_idx(start_pt, sample_region_delta_row, sample_region_delta_col, mbr, row_span, col_span)
        gt_reachable_segments = get_reachable_segments(start_grid, gt_rn, coarse_grid_idx, sample_region_grid_idx.mbr)
        pred_reachable_segments = get_reachable_segments(start_grid, pred_rn, coarse_grid_idx, sample_region_grid_idx.mbr)
        gt_data = np.asarray(generate_image(gt_reachable_segments, sample_region_grid_idx, gt_rn, str(i) + '_gt', image_output_dir, write_images))
        pred_data = np.asarray(generate_image(pred_reachable_segments, sample_region_grid_idx, pred_rn, str(i) + '_pred', image_output_dir, write_images))
        pred_mask = pred_data > 0
        gt_mask = gt_data > 0
        precision, recall, f1 = cal_geometry_metrics(pred_mask, gt_mask)
        invalid_sample = not np.any(pred_mask & gt_mask)
        if np.isnan(precision) or np.isnan(recall) or np.isnan(f1):
            nan_cnt += 1
            precision, recall, f1 = 0.0, 0.0, 0.0
        if invalid_sample:
            zero_overlap_cnt += 1
        precision_all += precision
        recall_all += recall
        f1_all += f1
    precision_all /= nb_samples
    recall_all /= nb_samples
    f1_all /= nb_samples
    topo_f1_from_avg_pr = cal_f1_from_precision_recall(precision_all, recall_all)
    print('precision:{}, recall:{}, f1:{}, f1_from_avg_pr:{}'.format(precision_all, recall_all, f1_all, topo_f1_from_avg_pr))
    if return_details:
        return {
            "precision": precision_all,
            "recall": recall_all,
            "f1": f1_all,
            "topo_f1_from_avg_pr": topo_f1_from_avg_pr,
            "evaluated_samples": nb_samples,
            "valid_samples": nb_samples,
            "invalid_samples": nan_cnt,
            "zero_overlap_samples": zero_overlap_cnt,
            "candidate_cells": len(non_empty_grids),
            "gt_candidate_cells": len(gt_non_empty_grid),
            "pred_candidate_cells": len(pred_non_empty_grid),
            "common_candidate_cells": len(common_non_empty_grid),
            "status": "ok_common_sampling_all_samples_zero_overlap_as_zero",
        }
    return precision_all, recall_all, f1_all


def get_non_empty_grid(gt_rn, grid_idx):
    grid2segments = {}
    for i in range(grid_idx.row_num):
        for j in range(grid_idx.col_num):
            query_mbr = grid_idx.get_mbr_by_matrix_idx(i, j)
            result_segments = gt_rn.range_query(query_mbr)
            if len(result_segments) > 0:
                grid2segments[(i, j)] = result_segments
    return grid2segments


def _mbr_to_box(mbr):
    return box(mbr.min_lng, mbr.min_lat, mbr.max_lng, mbr.max_lat)


def _edge_linestring(rn, edge):
    coords = rn.edges[edge]['coords']
    return LineString([(coord.lng, coord.lat) for coord in coords])


def _edge_intersects_mbr(rn, edge, mbr):
    try:
        return _edge_linestring(rn, edge).intersects(_mbr_to_box(mbr))
    except Exception:
        return False


def _node_in_mbr(node, mbr):
    return mbr.contains(node[1], node[0])


def get_reachable_segments(start_grid, rn, grid_idx, sample_region_mbr):
    reachable_segments = set()
    start_grid_mbr = grid_idx.get_mbr_by_matrix_idx(start_grid[0], start_grid[1])
    start_segments = rn.range_query(start_grid_mbr)
    open_node = set()
    close_node = set()
    for u, v in start_segments:
        if _edge_intersects_mbr(rn, (u, v), sample_region_mbr):
            reachable_segments.add((u, v))
        if _node_in_mbr(u, sample_region_mbr):
            open_node.add(u)
        if _node_in_mbr(v, sample_region_mbr):
            open_node.add(v)
        for nei in rn.neighbors(v):
            edge = (v, nei)
            if _edge_intersects_mbr(rn, edge, sample_region_mbr):
                reachable_segments.add(edge)
            if _node_in_mbr(nei, sample_region_mbr):
                reachable_segments.add((v, nei))
                open_node.add(nei)
    while len(open_node) > 0:
        v = open_node.pop()
        close_node.add(v)
        for nei in rn.neighbors(v):
            edge = (v, nei)
            if _edge_intersects_mbr(rn, edge, sample_region_mbr):
                reachable_segments.add(edge)
            if nei not in close_node and _node_in_mbr(nei, sample_region_mbr):
                open_node.add(nei)
    return reachable_segments


def _extract_lines(geom):
    if geom is None or geom.is_empty:
        return []
    if isinstance(geom, LineString):
        return [geom]
    if isinstance(geom, MultiLineString):
        return [line for line in geom.geoms if not line.is_empty]
    if isinstance(geom, GeometryCollection):
        lines = []
        for part in geom.geoms:
            lines.extend(_extract_lines(part))
        return lines
    return []


def _clip_line_to_mbr(coords, mbr):
    if len(coords) < 2:
        return []
    line = LineString([(coord.lng, coord.lat) for coord in coords])
    try:
        return _extract_lines(line.intersection(_mbr_to_box(mbr)))
    except Exception:
        return []


def _matrix_idx_clipped(grid_idx, lat, lng):
    eps_lat = max(grid_idx.lat_interval * 1e-9, 1e-12)
    eps_lng = max(grid_idx.lng_interval * 1e-9, 1e-12)
    lat = min(max(lat, grid_idx.mbr.min_lat), grid_idx.mbr.max_lat - eps_lat)
    lng = min(max(lng, grid_idx.mbr.min_lng), grid_idx.mbr.max_lng - eps_lng)
    return grid_idx.get_matrix_idx(lat, lng)


def get_sample_region_grid_idx(start_pt, sample_region_delta_row, sample_region_delta_col, mbr, row_span, col_span):
    sample_region_min_lat = max(start_pt[0] - sample_region_delta_row / 2.0, mbr.min_lat)
    sample_region_min_lng = max(start_pt[1] - sample_region_delta_col / 2.0, mbr.min_lng)
    sample_region_max_lat = min(start_pt[0] + sample_region_delta_row / 2.0, mbr.max_lat)
    sample_region_max_lng = min(start_pt[1] + + sample_region_delta_col / 2.0, mbr.max_lng)
    sample_region_mbr = MBR(sample_region_min_lat, sample_region_min_lng, sample_region_max_lat, sample_region_max_lng)
    sample_region_row_num = int((sample_region_mbr.max_lat - sample_region_mbr.min_lat) / row_span)
    sample_region_col_num = int((sample_region_mbr.max_lng - sample_region_mbr.min_lng) / col_span)
    sample_region_grid_idx = Grid(sample_region_mbr, sample_region_row_num, sample_region_col_num)
    return sample_region_grid_idx


def generate_image(segments, sample_region_grid_idx, rn, filename, output_dir='./test', write_image=True):
    img = np.zeros((sample_region_grid_idx.row_num, sample_region_grid_idx.col_num), dtype=np.uint8)
    # print("img: {}".format(img.shape))
    for eid in segments:
        # eid: [lng, lat]
        coords = rn.edges[eid]['coords']
        visible_lines = _clip_line_to_mbr(coords, sample_region_grid_idx.mbr)
        for line in visible_lines:
            line_coords = list(line.coords)
            for i in range(len(line_coords) - 1):
                start_lng, start_lat = line_coords[i]
                end_lng, end_lat = line_coords[i + 1]
                try:
                    y1, x1 = _matrix_idx_clipped(sample_region_grid_idx, start_lat, start_lng)
                    y2, x2 = _matrix_idx_clipped(sample_region_grid_idx, end_lat, end_lng)
                    cv2.line(img, (x1, y1), (x2, y2), 255, 1, lineType=cv2.LINE_8)
                except IndexError:
                    continue
    if write_image:
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
        cv2.imwrite(os.path.join(output_dir, '{}.png'.format(filename)), img)
    return img
