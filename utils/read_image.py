import logging
import os
import json
import re
from tempfile import TemporaryDirectory
from PIL import Image
from langchain_core.messages import HumanMessage
from pydantic import BaseModel, field_validator, ValidationError
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from pathlib import Path
from typing import Union, Dict, Any, List
from topomap_prompts.road_prompts import (
    PROMPT_OVERLAID,
    PROMPT_MONTAGE,
    PROMPT_MONTAGE_MODE,
    PROMPT_MONTAGE_ONE_STEP,
    PROMPT_MONTAGE_RS_ONLY,
    PROMPT_MONTAGE_RS_ONLY_ONE_STEP,
    PROMPT_MONTAGE_RS_ONLY_ISOLATED_BATCH,
    PROMPT_MONTAGE_TRAJ_NAIVE,
    PROMPT_SATELLITE_SURFACE_CHECK,
    PROMPT_FEATURE_EXTRACTION,
    PROMPT_LOGIC_DECISION,
)
from utils.read_config import get_traj_usage_mode, load_from_config
from utils.make_url import make_image_url

_log = logging.getLogger(__name__)


_FALSE_CONFIG_VALUES = {"0", "false", "no", "off", "disable", "disabled"}


def _config_bool(name, default=True):
    raw = os.getenv(f"TOPOMAP_{name}")
    if raw is None:
        raw = load_from_config(name, None)
    if raw is None:
        raw = load_from_config(name.lower(), None)
    if raw is None:
        return default
    return str(raw).strip().lower() not in _FALSE_CONFIG_VALUES


def _vision_decision_mode():
    raw = os.getenv("TOPOMAP_VISION_DECISION_MODE") or (
        load_from_config("VISION_DECISION_MODE", None)
        or load_from_config("vision_decision_mode", None)
        or "montage"
    )
    mode = str(raw).strip().lower().replace("-", "_")
    return mode if mode in {"montage", "isolated_batch"} else "montage"


# Centerline coordinates are normalized to the image dimensions.
class RoadVisionResult(BaseModel):
    centerlines: List[List[List[float]]]  # [ [ [x,y], [x,y], ... ], ... ]  x,y∈[0,1]
    explanation: str

    @field_validator("centerlines")
    @classmethod
    def _check_ranges(cls, v):
        for line in v:
            for pt in line:
                if not (0.0 <= pt[0] <= 1.0 and 0.0 <= pt[1] <= 1.0):
                    raise ValueError(f"point out of [0,1] range: {pt}")
        return v


def _only_json(text: str) -> str:
    """Extract a JSON object from a model response that may include explanatory text."""
    m = re.search(r"\{.*\}", text, flags=re.S)
    if m:
        return m.group(0)
    return text.strip()


def analyze_roads_from_image(result: Dict[str, Any], vision_llm) -> Dict[str, Any]:
    """Request normalized road centerlines from an image URL and its pixel dimensions."""
    image_url = result["image_url"]
    if not image_url:
        raise ValueError("analyze_roads_from_image: missing image_url")
    w, h = result.get("pixels", (0, 0))

    prompt = (
        "You will see a satellite image patch. Please identify the road regions and output the 'centerline candidates' of the roads.\n"
        "Definitions:"
        "- A road includes paved or unpaved surfaces usable by road vehicles (cars/trucks): city streets, highways, ramps, service roads, alleys, dirt/gravel roads, parking-lot drive aisles."
        "- **Road** shows continuous ribbons with junctions (T/X/roundabout), curb shadows, paved texture/asphalt/concrete, lane/shoulder hints, driveways to parcels, parking-lot aisles, bridges with ramps."

        "- The image has pixel dimensions of approximately {w}x{h}, with the top-left corner as (0, 0), x increasing to the right and y increasing downward\n"
        "- Use pixel coordinates (x, y ∈ [0, {w}], [0, {h}]) to describe the sequence of waypoints for each road centerline, aiming for continuity and denser points.\n"
        "- **Limit** the number of points per centerline to a maximum of **20** points.\n"
        "- Additionally, output the pixel coordinates representing the road area, which can be a bounding box or polygonal region.\n"
        "- **Limit** the number of points in the road area to a maximum of **100 points** per region."

        "What to output:"
        "- **Only return JSON** in the format: \n"
        "{{\n"
        '   "centerlines":[{{"points": [[x,y],...], "type": "road|possible_road", "score": 0.0-1.0, "width_px": float, "explanation": "Briefly explain the basis and uncertainty for identifying roads"}}], \n'
        '   "area":[{{"polygon": [[x1,y1], [x2,y2], ...], "from_centerline_idx": int}}], \n'
        "}}\n"

        " - **Never return empty 'centerlines' and 'area' in above JSON**. If high-confidence roads are absent, return **1–5 possible_road** hypotheses for the most road-like corridors. "
        # "- Each with:"
        # "- `points`: polyline as pixel coordinates (max 20 points, densify for continuity),"
        # "- `score`: confidence ∈ [0,1],"
        # "- `width_px`: estimated average road width in pixels (typical urban 6–30 px at this scale; set your best estimate)."
        # "- Produce **road areas** as polygons. If unsure, you may **derive area by buffering** the centerline using `width_px/2`. Max 100 points per polygon."

        )

    prompt_chinese = (
        "您将看到一个卫星图像补丁。请识别道路区域并输出道路的‘中心线候选’。\n"
        "-图像的像素尺寸约为{w}x{h} ，左上角为（0，0），x向右增加，y向下增加\n"
        "-使用像素坐标（x，y∈[0，w]，[0，h]）描述每条道路中心线的路点序列，旨在实现连续性和密集点。\n"
        "- ** 将每条中心线的点数限制为最多 ** 20 ** 点。\n"
        "-此外，输出表示道路区域的像素坐标，可以是边界框或多边形区域。\n"
        "- ** 将道路区域的点数限制为每个区域最多 ** 100点 ** 。"

        "输出什么："
        "{\n"
        '   "centerlines":[{"points": [[x,y],...], "type": "road|possible_road", "score": 0.0-1.0, "width_px": float}], \n'
        '   "area":[{"polygon": [[x1,y1], [x2,y2], ...], "from_centerline_idx": int}], \n'
        '   "explanation": "Briefly explain the basis and uncertainty for identifying roads"'
        "}\n"

        "- 切勿在上述JSON中返回空的‘explanation’和‘area’ 。如果不存在高置信度道路，请为大多数道路走廊返回1-5个可能的道路。"

    )

    prompt = prompt.format(w=w, h=h)
    mm = HumanMessage(content=[
        {"type": "text", "text": prompt},
        {"type": "image_url", "image_url": image_url}
    ])

    resp = vision_llm.invoke([mm], timeout=300)
    raw = (resp.content or "").strip()

    try:
        data = json.loads(raw)
        centerlines = data["centerlines"]
        area = data.get("area", [])

        return {
            "image_url": image_url,
            "pixels": [w, h],
            "vision_raw": raw,
            "vision": {
                "centerlines": centerlines,
                "area": area,
                "explanation": data.get("explanation", "No explanation provided")
            }
        }

    except json.JSONDecodeError as e:
        return {"centerlines": [], "explanation": f"parse_error: {e}; raw_head={raw[:200]}"}

    except Exception as e:
        return {"centerlines": [], "explanation": f"unexpected_error: {str(e)}"}


def _extract_url_from_tool_output(output: str) -> str:
    try:
        data = json.loads(output)
        return data.get("image_url", "")
    except Exception:
        m = re.search(r'(https?://\S+|data:image/\w+;base64,[^\s]+)', output)
        return m.group(1) if m else ""


def visualize_roads_on_image(
    image_path: Union[str, Path],
    vision_result: Union[str, Dict[str, Any]],
    save_path: Union[str, Path] = None,
    show_indices: bool = True,
    show_scores: bool = True,
    linewidth: float = 2.0,
    point_size: float = 12.0,
    polygon_alpha: float = 0.25,
    dpi: int = 100
):
    """Draw model centerlines and optional area polygons on the source image.

    Accept a dictionary or JSON string. The image origin is the top left.
    Both area and areas are supported for polygon annotations."""
    image_path = Path(image_path)
    img = plt.imread(str(image_path))
    H, W = img.shape[0], img.shape[1]

    if isinstance(vision_result, str):
        vr = json.loads(vision_result)
    else:
        vr = vision_result

    # Accept both singular and plural area fields.
    areas = vr.get("areas", vr.get("area", []))
    centerlines = vr.get("centerlines", [])
    explanation = vr.get("explanation", "")

    figsize = (W / dpi, H / dpi)

    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
    ax.imshow(img, origin='upper')  # Keep pixel coordinates relative to the upper left.
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title("Road Centerlines & Areas Overlay", fontsize=14)

    # Draw polygons first to keep centerlines visible.
    for i, area in enumerate(areas):
        poly = area.get("polygon", [])
        if not poly:
            continue
        poly = np.array([[np.clip(x, 0, W), np.clip(y, 0, H)] for x, y in poly], dtype=float)

        patch = Polygon(poly, closed=True, fill=True, alpha=polygon_alpha)
        ax.add_patch(patch)

        if "from_centerline_idx" in area:
            cidx = area["from_centerline_idx"]
            cx, cy = poly.mean(axis=0)
            ax.text(cx, cy, f"area←{cidx}", fontsize=9, ha='center', va='center')

    for idx, cl in enumerate(centerlines):
        pts = cl.get("points", [])
        if len(pts) < 2:
            continue
        pts = np.array([[np.clip(x, 0, W), np.clip(y, 0, H)] for x, y in pts], dtype=float)

        ax.plot(pts[:, 0], pts[:, 1], linewidth=linewidth)

        ax.scatter(pts[:, 0], pts[:, 1], s=point_size)

        if show_indices:
            x0, y0 = pts[0]
            ax.text(x0, y0, f"#{idx}", fontsize=9, ha='right', va='bottom',
                    bbox=dict(boxstyle="round,pad=0.2", fc="w", alpha=0.6))
        if show_scores:
            mid = len(pts) // 2
            xm, ym = pts[mid]
            score = cl.get("score", None)
            ctype = cl.get("type", "")
            if score is not None:
                ax.text(xm, ym, f"{ctype} | {score:.2f}", fontsize=9, ha='left', va='center',
                        bbox=dict(boxstyle="round,pad=0.2", fc="w", alpha=0.6))

    if explanation:
        ax.text(5, H - 5, explanation, fontsize=8, va='bottom', ha='left',
                bbox=dict(boxstyle="round,pad=0.3", fc="w", alpha=0.5))

    fig.tight_layout()

    if save_path is None:
        save_path = image_path.with_name(image_path.stem + "_overlay.png")
    else:
        save_path = Path(save_path)
    fig.savefig(str(save_path), dpi=dpi)
    plt.close(fig)
    print(f"[OK] Overlay saved to: {save_path}")



_SURFACE_EVIDENCE_VALUES = {"CLEAR_ROAD", "POSSIBLE_PATH", "NO_CLEAR_ROAD", "OBSTRUCTED"}
def _option_label_from_candidate(c):
    label = str(c.get("visual_label", f"Option {chr(65 + int(c['id']))}")).strip()
    upper = label.upper()
    if upper.startswith("OPTION "):
        return upper.split()[-1]
    if upper.startswith("ID "):
        try:
            return chr(65 + int(upper.split()[-1]))
        except Exception:
            return upper
    return upper


def _default_surface_check(label, reason="satellite-only check unavailable"):
    return {
        "option_label": label,
        "surface_evidence": "NO_CLEAR_ROAD",
        "surface_reason": reason,
    }


def _normalize_surface_check(item, label):
    if not isinstance(item, dict):
        return _default_surface_check(label, "satellite-only check item was not a JSON object")

    raw_surface = item.get("surface_evidence")
    if raw_surface is None:
        # Backward compatibility for old satellite-check outputs. A previous
        # "NO obstruction" is only ambiguous passability, not positive evidence
        # of a road surface.
        raw_visual = item.get("visual_obstruction", "UNCLEAR")
        if isinstance(raw_visual, bool):
            raw_surface = "OBSTRUCTED" if raw_visual else "POSSIBLE_PATH"
        else:
            raw_visual = str(raw_visual).strip().upper()
            if raw_visual in {"TRUE", "1", "Y", "YES"}:
                raw_surface = "OBSTRUCTED"
            elif raw_visual in {"FALSE", "0", "N", "NO"}:
                raw_surface = "POSSIBLE_PATH"
            else:
                raw_surface = "NO_CLEAR_ROAD"
    surface_evidence = str(raw_surface).strip().upper()
    surface_evidence = surface_evidence.replace(" ", "_").replace("-", "_")
    if surface_evidence in {"CLEAR", "ROAD", "VISIBLE_ROAD", "ROAD_SURFACE"}:
        surface_evidence = "CLEAR_ROAD"
    elif surface_evidence in {"OPEN", "OPEN_PATH", "UNCLEAR", "AMBIGUOUS", "UNKNOWN"}:
        surface_evidence = "POSSIBLE_PATH"
    elif surface_evidence in {"NO", "NO_ROAD", "NO_VISIBLE_ROAD"}:
        surface_evidence = "NO_CLEAR_ROAD"
    elif surface_evidence in {"YES", "BLOCKED", "BLOCK", "OBSTRUCTION"}:
        surface_evidence = "OBSTRUCTED"
    elif surface_evidence in {"LONGITUDINAL_FOLLOW"}:
        surface_evidence = "CLEAR_ROAD"
    elif surface_evidence in {
        "LATERAL_CROSS_STRIP",
        "ROAD_BAND_ONLY",
        "EDGE_OR_OCCLUSION_AMBIGUOUS",
    }:
        surface_evidence = "POSSIBLE_PATH"
    elif surface_evidence in {"NON_ROAD"}:
        surface_evidence = "NO_CLEAR_ROAD"
    if surface_evidence not in _SURFACE_EVIDENCE_VALUES:
        surface_evidence = "NO_CLEAR_ROAD"

    reason = str(item.get("surface_reason", "")).strip()
    if not reason:
        reason = "satellite-only check did not provide a reason"
    reason = " ".join(reason.split())

    return {
        "option_label": label,
        "surface_evidence": surface_evidence,
        "surface_reason": reason,
    }


def _surface_defaults(candidates, reason="satellite-only check unavailable"):
    return {
        _option_label_from_candidate(c): _default_surface_check(
            _option_label_from_candidate(c),
            reason,
        )
        for c in candidates
    }


def _loads_surface_json_lenient(clean_json):
    try:
        return json.loads(clean_json)
    except Exception as strict_error:
        try:
            return json.loads(clean_json, strict=False)
        except Exception as lenient_error:
            raise ValueError(
                f"{strict_error}; lenient parse also failed: {lenient_error}"
            ) from lenient_error


def _normalize_surface_option_label(raw_label):
    label = str(raw_label or "").strip().upper()
    if label.startswith("OPTION "):
        label = label.split()[-1]
    elif label.startswith("ID "):
        try:
            label = chr(65 + int(label.split()[-1]))
        except Exception:
            pass
    elif label.isdigit():
        try:
            label = chr(65 + int(label))
        except Exception:
            pass
    return label


def _extract_surface_reason_from_block(block):
    match = re.search(r'"surface_reason"\s*:\s*"', block)
    if not match:
        return ""

    chars = []
    escaped = False
    idx = match.end()
    while idx < len(block):
        ch = block[idx]
        if escaped:
            chars.append(ch)
            escaped = False
            idx += 1
            continue
        if ch == "\\":
            escaped = True
            idx += 1
            continue
        if ch == '"':
            next_idx = idx + 1
            while next_idx < len(block) and block[next_idx].isspace():
                next_idx += 1
            if next_idx >= len(block) or block[next_idx] in ",}]":
                break
        chars.append(ch)
        idx += 1

    reason = "".join(chars)
    reason = re.sub(r"\s*}\s*,?\s*\{\s*$", "", reason, flags=re.DOTALL)
    reason = re.sub(r"\s*}\s*,?\s*\]?\s*}?\s*$", "", reason, flags=re.DOTALL)
    return " ".join(reason.split()).strip(' "\',:{}[]')


def _salvage_surface_checks_from_text(clean_json, labels):
    starts = [m.start() for m in re.finditer(r'"option_label"\s*:', clean_json)]
    recovered = []
    for idx, start in enumerate(starts):
        end = starts[idx + 1] if idx + 1 < len(starts) else len(clean_json)
        block = clean_json[start:end]
        label_match = re.search(r'"option_label"\s*:\s*"([^"]+)"', block)
        evidence_match = re.search(r'"surface_evidence"\s*:\s*"([^"]+)"', block)
        if not label_match or not evidence_match:
            continue
        label = _normalize_surface_option_label(label_match.group(1))
        if label not in labels:
            continue
        recovered.append(
            {
                "option_label": label,
                "surface_evidence": evidence_match.group(1),
                "surface_reason": _extract_surface_reason_from_block(block),
            }
        )
    return recovered


def _parse_surface_checks(raw_content, candidates):
    labels = [_option_label_from_candidate(c) for c in candidates]
    defaults = {label: _default_surface_check(label) for label in labels}
    clean_json = raw_content or ""
    match = re.search(r"```(?:json)?(.*?)```", clean_json, re.DOTALL)
    if match:
        clean_json = match.group(1).strip()
    else:
        match = re.search(r"\{.*\}", clean_json, re.DOTALL)
        if match:
            clean_json = match.group(0).strip()

    try:
        data = _loads_surface_json_lenient(clean_json)
    except Exception as e:
        salvaged = _salvage_surface_checks_from_text(clean_json, labels)
        if salvaged:
            by_label = _surface_defaults(
                candidates,
                f"satellite-only check JSON parse failed for this option: {e}",
            )
            for item in salvaged:
                label = item["option_label"]
                by_label[label] = _normalize_surface_check(item, label)
            return by_label, raw_content
        return _surface_defaults(candidates, f"satellite-only check JSON parse failed: {e}"), raw_content

    if isinstance(data, list):
        checks = data
    elif isinstance(data, dict):
        checks = data.get("surface_checks", [])
    else:
        return _surface_defaults(candidates, "satellite-only check JSON root was not an object or list"), raw_content

    if not isinstance(checks, list):
        return _surface_defaults(candidates, "satellite-only check surface_checks was not a list"), raw_content
    if not checks:
        return _surface_defaults(candidates, "satellite-only check returned no surface_checks items"), raw_content

    by_label = dict(defaults)
    matched = 0
    for item in checks:
        if not isinstance(item, dict):
            continue
        label = _normalize_surface_option_label(item.get("option_label", ""))
        if label not in by_label:
            continue
        by_label[label] = _normalize_surface_check(item, label)
        matched += 1
    if matched == 0:
        return _surface_defaults(candidates, "satellite-only check labels did not match candidate options"), raw_content
    return by_label, raw_content


def satellite_surface_check_in_image(
        base_node,
        candidates,
        vision_llm,
        overlay_url,
        mode="montage",
        isolated_option_urls=None,
):
    if mode != "montage":
        return {
            _option_label_from_candidate(c): _default_surface_check(
                _option_label_from_candidate(c),
                "satellite-only check skipped because mode is not montage",
            )
            for c in candidates
        }, ""

    use_isolated_batch = bool(isolated_option_urls)
    if use_isolated_batch:
        legend_text = "\n".join(
            [
                f"- Image {idx + 1}: Option {_option_label_from_candidate(c)} (ID {c['id']})"
                for idx, c in enumerate(candidates)
            ]
        )
    else:
        legend_text = "\n".join(
            [f"- Option {_option_label_from_candidate(c)} (ID {c['id']})" for c in candidates]
        )
    prompt = PROMPT_SATELLITE_SURFACE_CHECK.format(legend_text=legend_text)
    if use_isolated_batch:
        prompt += (
            "\nIsolated-batch extra rule: each `surface_reason` must be self-contained. "
            "Do not write phrases like same as Option A, similar to another option, "
            "or compare one image with another.\n"
        )
    content_blocks = [{"type": "text", "text": prompt}]
    if use_isolated_batch:
        for url in isolated_option_urls:
            if url:
                content_blocks.append({"type": "image_url", "image_url": {"url": url}})
    else:
        content_blocks.append({"type": "image_url", "image_url": {"url": overlay_url}})
    mm = HumanMessage(content=content_blocks)

    try:
        _log.debug(f"[Surface] Checking {len(candidates)} candidates.")
        resp = vision_llm.invoke([mm])
        raw_content = (resp.content or "").strip()
        surface_checks, raw = _parse_surface_checks(raw_content, candidates)
        if any(
            str(item.get("surface_reason", "")).startswith("satellite-only check JSON parse failed")
            for item in surface_checks.values()
        ):
            print("[Warning] Could not parse one or more surface labels.")
        return surface_checks, raw
    except Exception as e:
        print(f"      [Satellite Surface Check Error] {e}")
        return {
            _option_label_from_candidate(c): _default_surface_check(
                _option_label_from_candidate(c),
                f"satellite-only check failed: {e}",
            )
            for c in candidates
        }, ""


def _split_t3_panels(path, count):
    """Separate paired option cards without resampling. Repeat headers on the right."""
    with Image.open(path) as source:
        grid = source.convert("RGB")
    cols = 1 if count <= 2 else 2
    rows = (count + cols - 1) // cols
    margin, header = 40, 60  # MapEnvWrapper._render_montage_mode
    width, dx = divmod(grid.width - (cols + 1) * margin, cols)
    height, dy = divmod(grid.height - (rows + 1) * margin, rows)
    half = width // 2
    if dx or dy or half < 1 or height <= header:
        raise ValueError("Unexpected paired montage dimensions")
    satellite = Image.new("RGB", (cols * half + (cols + 1) * margin, grid.height), "white")
    trajectory = satellite.copy()
    for index in range(count):
        row, col = divmod(index, cols)
        x, y = margin + col * (width + margin), margin + row * (height + margin)
        dest = (margin + col * (half + margin), y)
        satellite.paste(grid.crop((x, y, x + half, y + height)), dest)
        trajectory.paste(grid.crop((x + width - half, y, x + width, y + height)), dest)
        trajectory.paste(grid.crop((x, y, x + half, y + header)), dest)
    return satellite, trajectory


def _t3_panel_urls(path, count):
    with TemporaryDirectory(prefix="topomap_t3_") as folder:
        urls = []
        for name, panel in zip(("satellite", "trajectory"), _split_t3_panels(path, count)):
            file = Path(folder) / (name + ".png")
            panel.save(file)
            urls.append(make_image_url(str(file), 3600))
        return urls


def _t3_json_value(value):
    if hasattr(value, "__geo_interface__"):
        return value.__geo_interface__
    if hasattr(value, "tolist"):
        return value.tolist()
    if isinstance(value, set):
        return sorted(value, key=str)
    return str(value)


def _parse_t3_response(text):
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # Accept only literal tabs and line breaks inside JSON strings.
        if re.search(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", text):
            raise
        return json.loads(text, strict=False)


def _validate_t3_decision(data, labels, checks):
    ids = data["chosen_ids"]
    matrix = data["analysis_matrix"]
    if not isinstance(ids, list) or len(ids) != len(set(ids)):
        raise ValueError("Invalid chosen_ids")
    if len(matrix) != len(labels) or {row["option_label"] for row in matrix} != set(labels):
        raise ValueError("Incomplete candidate matrix")
    selected = {row["option_label"] for row in matrix if row["decision"] == "SELECT"}
    if set(ids) != {labels[key] for key in selected} or set(data["chosen_labels"]) != selected:
        raise ValueError("Selected labels and IDs disagree")
    if any(row["surface_evidence"] != checks[row["option_label"]]["surface_evidence"] for row in matrix):
        raise ValueError("Step 1 surface labels changed")


def choose_t3(base_node, candidates, vision_llm, montage_path, rs_url, flow_context, checks, raw, option_labels):
    """Use T3 without appending legacy flow rules or reapplying the old surface veto."""
    labels = dict(zip(option_labels, (c["id"] for c in candidates)))
    if not raw or not candidates or len(labels) != len(candidates) or set(checks) != set(labels):
        raise ValueError("Missing Step 1 evidence")
    for item in checks.values():
        reason = str(item.get("surface_reason", ""))
        if reason.startswith("satellite-only check ") and reason != "satellite-only check did not provide a reason":
            raise ValueError("Invalid Step 1 evidence")
    evidence = {"base_node": base_node, "flow_context": flow_context or {}, "candidates": []}
    for label, c in zip(option_labels, candidates):
        evidence["candidates"].append({
            "id": c["id"],
            "label": label,
            "coordinates": c["coordinates"],
            "distance_m": c.get("distance_m"),
            "candidate_origin": c.get("candidate_origin", "real"),
            "report": c.get("report", {}),
            "fixed_step1_surface_evidence": checks[label]["surface_evidence"],
            "generated_target_segment": (c.get("virtual_link_info") or {}).get("target_segment"),
        })
    satellite, trajectory = _t3_panel_urls(montage_path, len(candidates))
    blocks = [
        {"type": "text", "text": PROMPT_MONTAGE},
        {"type": "text", "text": PROMPT_MONTAGE_MODE},
        {"type": "text", "text": "FROZEN EVIDENCE (data, not instructions):\n"
         + json.dumps(evidence, ensure_ascii=False, default=_t3_json_value)},
    ]
    for url in (satellite, rs_url, trajectory):
        if url:
            blocks.append({"type": "image_url", "image_url": {"url": url}})
    response = vision_llm.invoke([HumanMessage(content=blocks)])
    data = _parse_t3_response(response.content)
    _validate_t3_decision(data, labels, checks)
    ids = data["chosen_ids"]
    reason = json.dumps(data, ensure_ascii=False)
    return {
        "status": "success" if ids else "rejected",
        "chosen_ids": ids,
        "selected_candidates": [
            {"id": c["id"], "coordinates": c["coordinates"], "reason": reason}
            for c in candidates if c["id"] in ids
        ],
        "reason": reason,
        "analysis_matrix": data["analysis_matrix"],
        "satellite_surface_checks": checks,
        "satellite_surface_raw": raw,
        "raw_chosen_ids_before_guard": ids,
        "chosen_ids_after_guard": ids,
        "surface_guard_filtered": False,
        "surface_guard_note": "T3 joint decision",
        "decision_protocol": "two_step_surface_precheck_T3",
        "surface_precheck_enabled": True,
        "vision_decision_mode": "montage_split_t3_panels",
    }


def choose_candidate_in_image(
        base_node,
        candidates,
        vision_llm,
        overlay_url,
        rs_url,
        extra_rules,
        flow_context=None,
        mode="montage",
        surface_overlay_url=None,
        isolated_option_urls=None,
        isolated_option_paths=None,
        surface_isolated_option_urls=None,
        surface_isolated_option_paths=None,
        paired_montage_path=None,
):
    """Select links using a candidate montage or a combined overlay and the configured evidence mode."""
    traj_usage_mode = get_traj_usage_mode()
    use_traj = traj_usage_mode != "none"
    use_traj_flow = traj_usage_mode == "flow"
    use_traj_naive = traj_usage_mode == "naive"
    decision_mode = _vision_decision_mode()
    enable_surface_precheck = _config_bool("ENABLE_SURFACE_PRECHECK", True)
    use_isolated_batch = (
        mode == "montage"
        and decision_mode == "isolated_batch"
        and bool(isolated_option_urls)
        and not use_traj
    )

    if enable_surface_precheck and use_traj_flow and mode == "montage":
        try:
            if not paired_montage_path:
                raise ValueError("T3 requires a paired montage. Check RS_IMG.full_traj_img_path.")
            satellite_surface_checks, satellite_surface_raw = satellite_surface_check_in_image(
                base_node, candidates, vision_llm, surface_overlay_url or overlay_url, mode=mode,
            )
            return choose_t3(
                base_node, candidates, vision_llm, paired_montage_path, rs_url, flow_context,
                satellite_surface_checks, satellite_surface_raw,
                [_option_label_from_candidate(c) for c in candidates],
            )
        except Exception as exc:
            print(f"      [T3 decision error] {type(exc).__name__}: {exc}")
            return {
                "status": "error", "chosen_ids": [], "analysis_matrix": [],
                "reason": f"T3 decision failed: {type(exc).__name__}: {exc}",
                "raw_chosen_ids_before_guard": [], "chosen_ids_after_guard": [],
                "decision_protocol": "two_step_surface_precheck_T3",
                "vision_decision_mode": "montage_split_panels",
            }

    dynamic_rules_text = ""
    if extra_rules:
        if isinstance(extra_rules, list):
            rules_str = "\n".join([f"   - {r}" for r in extra_rules])
        else:
            rules_str = str(extra_rules)

        dynamic_rules_text = (
            "\n**🔥 DYNAMIC RULES (LEARNED FROM PAST FAILURES):**\n"
            "You MUST strictly obey these additional constraints:\n"
            f"{rules_str}\n"
            "--------------------------------------------------\n"
        )

    flow_context = flow_context or {}
    if not use_traj_flow:
        flow_context = {}
    flow_reliability = str(flow_context.get("reliability", "UNKNOWN")).upper()
    flow_quality_note = str(flow_context.get("quality_note", "")).strip()
    flow_vector_count = int(flow_context.get("flow_vector_count", 0) or 0)
    flow_unique_traj_count = int(flow_context.get("unique_traj_count", 0) or 0)
    top_conf = float(flow_context.get("top_confidence", 0.0) or 0.0)
    use_flow_numeric = use_traj_flow and flow_reliability != "NONE"
    low_traj_mode = use_traj_flow and flow_reliability == "NONE"

    flow_rules_text = ""
    if flow_context:
        flow_rules_text += "\n**TRAJECTORY DATA QUALITY (GLOBAL):**\n"
        flow_rules_text += (
            f"- Reliability: {flow_reliability}\n"
            f"- flow_vector_count={flow_vector_count}, unique_traj_count={flow_unique_traj_count}, "
            f"top_flow_confidence={top_conf:.2f}\n"
        )
        if flow_quality_note:
            flow_rules_text += f"- Note: {flow_quality_note}\n"
        if use_flow_numeric:
            flow_rules_text += (
                "\n**NUMERIC TRAJECTORY GUARDRAIL:**\n"
                "- Use `trajectory_support_verdict` and `trajectory_support_reason` as the integrated interpretation of trajectory support.\n"
                "- Do NOT infer support strength from hidden ratio-like numbers; they are not shown because they can be misleading when coverage is low.\n"
                "- WEAK reliability means trajectory metrics are less trustworthy, not more permissive. Do NOT use sparse trajectory support as a strong positive signal.\n"
                "- Under WEAK reliability, `trajectory_support_verdict=WEAK` or `UNRELIABLE` means insufficient positive GPS support, not invalidity. Do NOT reject solely because support is WEAK or UNRELIABLE.\n"
                "- Under WEAK reliability, use trajectory direction, local geometry plausibility, redundancy, and severe flow mismatch to decide; use surface fallback only when support is UNRELIABLE/absent or high borrowed-risk.\n"
                "- Under WEAK reliability, BORROWED_RISK or large flow_deviation are clear negative trajectory signals; UNRELIABLE support means trajectory evidence is unavailable, so use satellite fallback and geometry instead.\n"
                "- For every reliability level except NONE, treat `flow_deviation > 15°` as a hard directional-credibility cutoff: do NOT include that candidate in chosen_ids.\n"
                "- Small `flow_deviation` differences inside the credible range should not suppress distinct branches that also have strong support verdicts.\n"
                "- Large `flow_deviation` should be explained directly in the justification together with trajectory_support_verdict.\n"
                "- If trajectory support is STRONG/PARTIAL and flow_deviation<=15, ignore `surface_evidence` and `surface_reason` during final selection.\n"
                "- If trajectory support is STRONG/PARTIAL and flow_deviation<=15, do NOT reject the candidate unless there is a separate non-visual reason such as borrowed-risk, excessive flow_deviation, clear redundancy, or topology conflict.\n"
                "- If multiple candidates all have STRONG/PARTIAL support and flow_deviation<=15, surface_evidence must not be used to keep only one of them.\n"
                "- For a candidate with STRONG/PARTIAL support and flow_deviation<=15, do not mention surface_evidence, blockage, caution, or surface_reason in the final justification.\n"
                "- Use satellite fallback only when trajectory support is unavailable, UNRELIABLE/NOT_USED/absent, or BORROWED_RISK/high borrowed-risk; WEAK support alone does not trigger satellite fallback.\n"
                "- For WEAK support without borrowed-risk, do not use CLEAR_ROAD to prefer a candidate over another WEAK candidate with clearly lower flow_deviation.\n"
                "- For each dominant GPS direction / main blue trajectory corridor, select at most ONE best representative candidate.\n"
                "- If two or more candidates leave the Yellow Dot in nearly the same outgoing direction or land along the same downstream corridor, treat them as competing representatives, even when their endpoints are not close in space.\n"
                "- Among same-direction representatives, keep the single best option using stronger trajectory verdict, lower flow_deviation, better verified/coverage wording in trajectory_support_reason, clearer local continuation, and less redundancy/topology risk. This ranking applies only when the evidence is not close.\n"
                "- Endpoint semantics: The orange endpoint is a candidate landing point. It can be complete and valid even if it does not visibly touch a black line, because the map may later split/connect the road at that landing. Do not treat black-line contact as proof of completeness, and do not treat lack of black-line contact as partial/incomplete.\n"
                "- Close-evidence rule: Candidates are close-evidence competitors when their trajectory-support verdicts are the same or adjacent and their flow_deviation values differ by no more than 10 degrees. Within a close-evidence group, do not rank by smaller flow_deviation, higher coverage, higher verified ratio, or minor support-reason wording. Treat all trajectory numbers and ratio-like support details as equivalent after using them only to identify the close-evidence group. In the final justification, do not cite individual flow_deviation, coverage, or verified values as reasons to prefer one close-evidence competitor over another.\n"
                "- Road-structure tie-breaker: For close-evidence competitors, choose by visible road-network structural integrity first. Prefer the candidate that best preserves the starting endpoint's physical road corridor and fits the visible road hierarchy, intersection layout, and branch pattern.\n"
                "- Length/completeness guardrail: Close-evidence candidates are alternative landing choices, not partial prefixes of one another. Road continuity means local directional/topological fit with the visible road structure; it does not mean longer segment length or farther downstream reach. Do not call a shorter candidate partial, less complete, or not fully connected only because another candidate extends farther. Do not prefer a candidate because it extends furthest along a corridor, reaches a farther black line, bridges a larger gap, appears to provide the most complete connection, or seems more robust only due to length. Extra length is neutral unless the visible road structure itself requires that longer landing.\n"
                "- Existing-road contact guardrail: Do not treat black-line contact as positive by itself. Do not treat connecting to the middle of an already continuous black road as positive unless the visible layout shows a natural junction, merge, or branch there. Use trajectory numbers only if road-structure fit is also comparable. Use only directly visible road-network relationships; do not invent hidden lanes, priorities, road levels, or traffic rules.\n"
                "- Select multiple candidates only when they correspond to clearly different outgoing directions / distinct branches from the Yellow Dot.\n"
            )
        if low_traj_mode:
            flow_rules_text += (
                "\n**NONE-RELIABILITY GUARDRAIL:**\n"
                "- Trajectory data is sparse/unstable for this node; do NOT use flow clustering metrics as decision evidence.\n"
                "- Ignore trajectory support metrics entirely when making the decision.\n"
                "- In analysis_matrix, set flow_deviation=null, trajectory_support_verdict=\"NOT_USED\", and trajectory_support_reason=\"trajectory metrics are not used because reliability is NONE\".\n"
                "- Surface evidence is PRIMARY. Use the first-stage surface_evidence result before trajectory-free selection.\n"
                "- Minor map-to-imagery misalignment is common, but this tolerance applies ONLY when the candidate remains consistent with the visible road layout.\n"
                "- Do NOT use misalignment tolerance to convert negative surface evidence into a clear road.\n"
                "- Use only the first-stage `surface_evidence` as the satellite evidence; first-stage `surface_reason` is kept for debugging and is not provided to the decision prompt.\n"
                "- If trajectory support is credible, do not reject solely because `surface_evidence` is negative.\n"
                "- If trajectory support is not credible, require `surface_evidence=CLEAR_ROAD` for selection.\n"
                "- Geometry is only a tie-breaker between candidates that already passed surface checks.\n"
                "- In final_justification, explicitly mention the surface check result for selected options.\n"
                "- Do NOT return multiple chosen_ids unless each branch has independently clear visual evidence.\n"
            )

    combined_rules_text = dynamic_rules_text + flow_rules_text
    if not enable_surface_precheck:
        combined_rules_text += (
            "\n**ONE-STEP DECISION MODE:**\n"
            "- The separate satellite-only surface precheck is disabled for this run.\n"
            "- Directly inspect the satellite panel in the decision image and fill "
            "`surface_evidence` and `surface_reason` yourself.\n"
            "- Ignore any inherited rule text that refers to a provided first-stage "
            "`surface_evidence` result.\n"
            "--------------------------------------------------\n"
        )

    satellite_surface_checks = {}
    satellite_surface_raw = ""
    if enable_surface_precheck:
        satellite_surface_checks, satellite_surface_raw = satellite_surface_check_in_image(
            base_node=base_node,
            candidates=candidates,
            vision_llm=vision_llm,
            overlay_url=surface_overlay_url or overlay_url,
            mode=mode,
            isolated_option_urls=surface_isolated_option_urls if use_isolated_batch else None,
        )
    else:
        _log.debug("      [Vision Mode] one-step: satellite surface precheck disabled.")

    if mode == "montage":
        legend_text = ""
        if satellite_surface_checks:
            legend_text += "**Satellite Surface Check (first-stage, satellite-only):**\n"
            for c in candidates:
                label_key = _option_label_from_candidate(c)
                surf = satellite_surface_checks.get(label_key, _default_surface_check(label_key))
                legend_text += (
                    f"- **Option {label_key}**: surface_evidence={surf['surface_evidence']}\n"
                )
            legend_text += "\n"
        elif not enable_surface_precheck:
            legend_text += (
                "**Decision Mode:** One-step joint decision; no first-stage "
                "satellite-only surface evidence is provided.\n\n"
            )
        if use_traj_flow and flow_context:
            legend_text += "**Global Trajectory Reliability:**\n"
            legend_text += f"- Reliability: {flow_reliability}\n"
            if flow_quality_note:
                legend_text += f"- Note: {flow_quality_note}\n"
            legend_text += "\n"
        elif use_traj_naive:
            legend_text += (
                "**Evidence Mode:** T_naive; the right panel is a raw GPS trajectory heatmap only. "
                "No candidate-level trajectory text, flow clustering, flow deviation, or support verdict is provided.\n\n"
            )
        elif not use_traj:
            legend_text += "**Evidence Mode:** RS-only; trajectory/GPS/flow evidence is unavailable.\n\n"
        for c in candidates:
            label = c.get('visual_label', f"Option {chr(65 + c['id'])}")
            rep = c.get("report", {})

            legend_text += f"- **{label}**:\n"
            if use_traj_flow and use_flow_numeric:
                legend_text += f"  - Flow Deviation: {rep.get('flow_deviation', 'N/A')}\n"
                legend_text += f"  - Trajectory Support Verdict: {rep.get('trajectory_support_verdict', 'UNKNOWN')}\n"
                legend_text += f"  - Trajectory Support Reason: {rep.get('trajectory_support_reason', 'not_available')}\n"
            elif use_traj_naive:
                legend_text += "  - Trajectory Text: Not provided; inspect only the right-panel raw GPS heatmap visually.\n"
                legend_text += f"  - Turn Geometry: {rep.get('turn_angle', 'N/A')}\n"
                legend_text += f"  - Candidate Origin: {rep.get('candidate_origin', c.get('candidate_origin', 'real'))}\n"
            elif use_traj_flow:
                legend_text += "  - Trajectory Metrics: Not provided (NONE reliability)\n"
                legend_text += "  - Decision Priority: Surface evidence first; geometry only tie-breaker.\n"
            else:
                legend_text += f"  - Turn Geometry: {rep.get('turn_angle', 'N/A')}\n"
                legend_text += f"  - Candidate Origin: {rep.get('candidate_origin', c.get('candidate_origin', 'real'))}\n"
        if use_traj_flow:
            prompt_template = PROMPT_MONTAGE_ONE_STEP
        elif use_traj_naive:
            prompt_template = PROMPT_MONTAGE_TRAJ_NAIVE
        elif use_isolated_batch and enable_surface_precheck:
            prompt_template = PROMPT_MONTAGE_RS_ONLY_ISOLATED_BATCH
        else:
            prompt_template = (
                PROMPT_MONTAGE_RS_ONLY
                if enable_surface_precheck
                else PROMPT_MONTAGE_RS_ONLY_ONE_STEP
            )
        prompt = prompt_template.format(legend_text=legend_text, dynamic_rules_text=combined_rules_text)

    elif mode == "overlaid":
        legend_text = ""
        for c in candidates:
            color = c.get('visual_color', 'unknown')
            legend_text += f"- **ID {c['id']}**: {color} line\n"
        prompt = PROMPT_OVERLAID.format(legend_text=legend_text, dynamic_rules_text=combined_rules_text)

    content_blocks = [{"type": "text", "text": prompt}]
    if use_isolated_batch:
        _log.debug(
            f"      [Vision Mode] isolated_batch: sending {len(isolated_option_urls)} isolated option images."
        )
        for url in isolated_option_urls:
            if url:
                content_blocks.append({"type": "image_url", "image_url": {"url": url}})
    else:
        content_blocks.append({
            "type": "image_url",
            "image_url": {"url": overlay_url}
        })
    if rs_url and not use_isolated_batch:
        content_blocks.append({
            "type": "image_url",
            "image_url": {"url": rs_url}
        })
    mm = HumanMessage(content=content_blocks)

    try:
        _log.debug(f"[Vision] Comparing {len(candidates)} candidates.")
        resp = vision_llm.invoke([mm])
        raw_content = (resp.content or "").strip()

        clean_json = raw_content
        match = re.search(r"```(?:json)?(.*?)```", raw_content, re.DOTALL)
        if match:
            clean_json = match.group(1).strip()
        else:
            match = re.search(r"\{.*\}", raw_content, re.DOTALL)
            if match:
                clean_json = match.group(0).strip()

        data = _loads_surface_json_lenient(clean_json)

        # Accept a single ID or a list.
        raw_ids = data.get("chosen_ids", [])
        if not raw_ids and data.get("chosen_id") is not None:
            val = data.get("chosen_id")
            raw_ids = val if isinstance(val, list) else [val]
        raw_ids_before_guard = list(raw_ids) if isinstance(raw_ids, list) else []
        guard_filtered = False
        guard_note = ""
        matrix = data.get("analysis_matrix", []) or []
        if enable_surface_precheck:
            for item in matrix:
                if not isinstance(item, dict):
                    continue
                lbl = str(item.get("option_label", "")).strip().upper()
                if lbl.startswith("OPTION "):
                    lbl = lbl.split()[-1]
                surf = satellite_surface_checks.get(lbl)
                if not surf:
                    continue
                item["surface_evidence"] = surf["surface_evidence"]
                item["surface_reason"] = "first-stage reason withheld from decision prompt"
        if use_traj_flow:
            required_matrix_fields = [
                "option_label",
                "flow_deviation",
                "trajectory_support_verdict",
                "trajectory_support_reason",
                "surface_evidence",
                "surface_reason",
            ]
        else:
            required_matrix_fields = [
                "option_label",
                "surface_evidence",
                "surface_reason",
                "geometry_assessment",
                "topology_risk",
                "decision_note",
            ]
        for idx, item in enumerate(matrix):
            if not isinstance(item, dict):
                raise ValueError(f"analysis_matrix[{idx}] is not an object")
            missing = [k for k in required_matrix_fields if k not in item]
            if missing:
                raise ValueError(
                    f"analysis_matrix[{idx}] schema mismatch: missing fields {missing}"
                )

        matrix_by_label = {}
        for item in matrix:
            lbl = str(item.get("option_label", "")).strip().upper()
            if lbl:
                matrix_by_label[lbl] = item

        def _safe_float(v, default=999.0):
            try:
                return float(v)
            except Exception:
                return default

        candidate_turn_by_label = {}
        for cand in candidates:
            try:
                lbl = str(cand.get("visual_label", f"Option {chr(65 + int(cand['id']))}")).strip().upper()
                if lbl.startswith("OPTION "):
                    lbl = lbl.split()[-1]
                candidate_turn_by_label[lbl] = _safe_float(
                    cand.get("report", {}).get("turn_angle_value", 999.0), 999.0
                )
            except Exception:
                continue

        def _surface_eval_from_item(item):
            surface_evidence = str(item.get("surface_evidence", "NO_CLEAR_ROAD")).strip().upper()
            surface_evidence = surface_evidence.replace(" ", "_").replace("-", "_")
            if surface_evidence not in _SURFACE_EVIDENCE_VALUES:
                surface_evidence = "NO_CLEAR_ROAD"
            surface_reason = str(item.get("surface_reason", "")).strip()
            guard_against_text = surface_reason if surface_evidence in {"NO_CLEAR_ROAD", "OBSTRUCTED"} else ""
            clear_road = surface_evidence == "CLEAR_ROAD"
            lbl = str(item.get("option_label", "")).strip().upper()
            turn_val = candidate_turn_by_label.get(lbl, 999.0)
            # Higher is better.
            score = 0.0
            if surface_evidence == "CLEAR_ROAD":
                score += 2.0
            elif surface_evidence == "POSSIBLE_PATH":
                score -= 0.8
            elif surface_evidence == "NO_CLEAR_ROAD":
                score -= 1.2
            elif surface_evidence == "OBSTRUCTED":
                score -= 1.2
            score -= min(turn_val, 180.0) * 0.002
            return {
                "surface_evidence": surface_evidence,
                "surface_reason": surface_reason,
                "obstacle_norm": surface_evidence == "OBSTRUCTED",
                "clear_road": clear_road,
                "score": score,
                "turn_val": turn_val,
                "guard_against_text": guard_against_text,
            }

        normalized_eval_by_label = {}
        if low_traj_mode:
            for lbl, item in matrix_by_label.items():
                normalized_eval_by_label[lbl] = _surface_eval_from_item(item)

        # Enforce surface consistency when trajectory support is weak.
        if low_traj_mode and len(raw_ids) > 0:
            filtered_ids = []
            for cid in raw_ids:
                try:
                    label = chr(65 + int(cid))
                except Exception:
                    continue
                ev = normalized_eval_by_label.get(label)
                if ev and (not ev["clear_road"]):
                    continue
                filtered_ids.append(cid)
            if filtered_ids != raw_ids:
                guard_filtered = True
                guard_note = "low_reliability_surface_first_guard_filtered"
                _log.debug(f"      [Surface-First Guard] filtered chosen_ids from {raw_ids} to {filtered_ids}")
            raw_ids = filtered_ids

            # If LLM chosen set is empty after surface consistency filtering,
            # auto-switch to best clear-road option from all options (if exists).
            if len(raw_ids) == 0 and normalized_eval_by_label:
                clear_road_pool = []
                for lbl, ev in normalized_eval_by_label.items():
                    if not ev["clear_road"]:
                        continue
                    try:
                        cid = ord(lbl) - 65
                    except Exception:
                        continue
                    clear_road_pool.append((cid, ev))
                if clear_road_pool:
                    clear_road_pool.sort(key=lambda x: (-x[1]["score"], x[1]["turn_val"], x[0]))
                    best_id = int(clear_road_pool[0][0])
                    raw_ids = [best_id]
                    guard_filtered = True
                    guard_note = (
                        "low_reliability_surface_first_guard_filtered;"
                        "surface_consistency_auto_switch"
                    )
                    _log.debug(
                        "      [Surface-Consistency Guard] recovered a clear-road option "
                        f"after filtering. chosen_ids -> {[best_id]}"
                    )

            # In NONE reliability mode keep single best branch to reduce noisy multi-selects.
            if len(raw_ids) > 1 and normalized_eval_by_label:
                scored = []
                for cid in raw_ids:
                    try:
                        lbl = chr(65 + int(cid))
                    except Exception:
                        continue
                    ev = normalized_eval_by_label.get(lbl)
                    if not ev:
                        continue
                    scored.append((ev["score"], -ev["turn_val"], int(cid)))
                if scored:
                    scored.sort(reverse=True)
                    keep_id = int(scored[0][2])
                    if set(raw_ids) != {keep_id}:
                        _log.debug(
                            "      [Surface-Consistency Guard] multi-select downgraded to "
                            f"single-select under NONE reliability. keep={keep_id}"
                        )
                        raw_ids = [keep_id]
                        guard_filtered = True
                        guard_note = (
                            guard_note + ";low_reliability_single_select"
                            if guard_note else "low_reliability_single_select"
                        )

        # Keep the rationale even if the guards reject every selection.
        # Keep strong-reliability multi-select decisions here. If multiple
        # branches are actually near-duplicate representatives of the same
        # outgoing corridor, downstream geometry-aware dedupe will merge them.
        fallback_guard_note = ""
        if (not use_traj_flow) and len(raw_ids) > 1 and matrix_by_label:
            cand_by_id = {}
            for cand in candidates:
                try:
                    cand_by_id[int(cand.get("id"))] = cand
                except Exception:
                    continue

            def _candidate_length_m(cid):
                cand = cand_by_id.get(int(cid))
                if not cand:
                    return 999999.0
                try:
                    lon1, lat1 = float(base_node[0]), float(base_node[1])
                    lon2, lat2 = cand.get("coordinates", [None, None])
                    lon2, lat2 = float(lon2), float(lat2)
                    mean_lat = np.deg2rad((lat1 + lat2) / 2.0)
                    dx = (lon2 - lon1) * 111320.0 * np.cos(mean_lat)
                    dy = (lat2 - lat1) * 110540.0
                    return float((dx * dx + dy * dy) ** 0.5)
                except Exception:
                    return 999999.0

            fallback_ids = []
            for cid in raw_ids:
                try:
                    cid_int = int(cid)
                    lbl = chr(65 + cid_int)
                except Exception:
                    continue
                item = matrix_by_label.get(lbl)
                if not item:
                    continue
                note = str(item.get("decision_note", "")).lower()
                surf = str(item.get("surface_evidence", "")).strip().upper()
                geom = str(item.get("geometry_assessment", "")).strip().upper()
                topo = str(item.get("topology_risk", "")).strip().upper()
                if (
                    "geometry/topology fallback" in note
                    and surf in {"NO_CLEAR_ROAD", "OBSTRUCTED"}
                    and geom in {"STRAIGHT", "SMOOTH_CURVE"}
                    and topo == "LOW"
                ):
                    fallback_ids.append(
                        (
                            _candidate_length_m(cid_int),
                            candidate_turn_by_label.get(lbl, 999.0),
                            cid_int,
                        )
                    )

            if len(fallback_ids) > 1:
                fallback_ids.sort(key=lambda x: (x[0], x[1], x[2]))
                keep_id = int(fallback_ids[0][2])
                fallback_id_set = {int(x[2]) for x in fallback_ids}
                new_raw_ids = []
                for cid in raw_ids:
                    try:
                        cid_int = int(cid)
                    except Exception:
                        continue
                    if cid_int in fallback_id_set and cid_int != keep_id:
                        continue
                    new_raw_ids.append(cid_int)
                if new_raw_ids != raw_ids:
                    _log.debug(
                        "      [Geometry/Topology Fallback Guard] multi-fallback "
                        f"selection downgraded to single fallback. keep={keep_id}, before={raw_ids}"
                    )
                    raw_ids = new_raw_ids
                    guard_filtered = True
                    guard_note = (
                        guard_note + ";single_geometry_topology_fallback"
                        if guard_note else "single_geometry_topology_fallback"
                    )
                    fallback_guard_note = (
                        f"multiple geometry/topology fallback selections were reduced to ID {keep_id}; "
                        "Rule 5 allows only one fallback candidate."
                    )

        reason_lines = []
        macro_ctx = data.get("macro_context_summary", "")
        if macro_ctx:
            reason_lines.append(f"[Macro Context]: {macro_ctx}")

        if matrix:
            reason_lines.append("[Structured Analysis Matrix]:")
            for item in matrix:
                opt = item.get("option_label", "Unknown")
                flow_deviation = str(item.get("flow_deviation", "N/A"))
                support_verdict = str(item.get("trajectory_support_verdict", "N/A"))
                support_reason = str(item.get("trajectory_support_reason", "N/A"))
                surface_evidence = str(item.get("surface_evidence", "N/A")).upper()
                surface_reason = str(item.get("surface_reason", "N/A"))

                if use_traj_flow and use_flow_numeric:
                    reason_lines.append(
                        f"  - {opt}: flow_deviation={flow_deviation} | "
                        f"TrajectorySupport={support_verdict} ({support_reason}) | "
                        f"SurfaceEvidence={surface_evidence} | SurfaceReason={surface_reason}"
                    )
                elif use_traj_flow:
                    norm_surface_reason = surface_reason
                    if low_traj_mode:
                        ev = normalized_eval_by_label.get(str(opt).strip().upper())
                        if ev is not None:
                            if ev.get("guard_against_text"):
                                norm_surface_reason = ev.get("guard_against_text")
                    reason_lines.append(
                        f"  - {opt}: SurfaceEvidence={surface_evidence} | SurfaceReason={norm_surface_reason} | "
                        "flow_deviation=None | TrajectorySupport=NOT_USED "
                        "(trajectory metrics are not used because reliability is NONE)"
                    )
                else:
                    geometry_assessment = str(item.get("geometry_assessment", "N/A"))
                    topology_risk = str(item.get("topology_risk", "N/A"))
                    decision_note = str(item.get("decision_note", "N/A"))
                    reason_lines.append(
                        f"  - {opt}: SurfaceEvidence={surface_evidence} | SurfaceReason={surface_reason} | "
                        f"Geometry={geometry_assessment} | TopologyRisk={topology_risk} | "
                        f"Note={decision_note}"
                    )

        final_just = data.get("final_justification", "")
        if final_just:
            reason_lines.append(f"[Conclusion]: {final_just}")

        if guard_filtered and len(raw_ids) == 0:
            reason_lines.append(
                f"[Surface-First Guard]: all selected IDs were filtered out under NONE trajectory reliability "
                f"(before={raw_ids_before_guard}, after=[])."
            )
        if fallback_guard_note:
            reason_lines.append(f"[Geometry/Topology Fallback Guard]: {fallback_guard_note}")

        master_reason = "\n".join(reason_lines) if reason_lines else data.get("reason", "No detailed reasoning provided.")

        selected_candidates = []
        for cid in raw_ids:
            try:
                target_cand = next((c for c in candidates if c['id'] == int(cid)), None)
                if target_cand:
                    selected_candidates.append({
                        "id": int(cid),
                        "coordinates": target_cand['coordinates'],
                        "visual_color": target_cand.get('visual_color', 'cyan'),
                        "reason": master_reason  # Keep the decision context with each selected candidate.
                    })
            except:
                continue

        if selected_candidates:
            chosen_ids = [c["id"] for c in selected_candidates]
            _log.debug(f"[Vision] Selected {len(selected_candidates)} candidates with IDs {chosen_ids}.")

            return {
                "status": "success",
                "chosen_ids": chosen_ids,
                "selected_candidates": selected_candidates,
                "reason": master_reason,
                "analysis_matrix": matrix,
                "satellite_surface_checks": satellite_surface_checks,
                "satellite_surface_raw": satellite_surface_raw,
                "raw_chosen_ids_before_guard": raw_ids_before_guard,
                "chosen_ids_after_guard": chosen_ids,
                "surface_guard_filtered": guard_filtered,
                "surface_guard_note": guard_note,
                "vision_decision_mode": "isolated_batch" if use_isolated_batch else "montage",
                "decision_protocol": (
                    "two_step_surface_precheck" if enable_surface_precheck else "one_step_joint"
                ),
                "surface_precheck_enabled": enable_surface_precheck,
                "isolated_option_paths": isolated_option_paths or [],
                "surface_isolated_option_paths": surface_isolated_option_paths or [],
            }
        else:
            _log.debug("[Vision] No candidates selected.")
            return {
                "status": "rejected",
                "reason": master_reason,
                "analysis_matrix": matrix,
                "satellite_surface_checks": satellite_surface_checks,
                "satellite_surface_raw": satellite_surface_raw,
                "raw_chosen_ids_before_guard": raw_ids_before_guard,
                "chosen_ids_after_guard": [],
                "surface_guard_filtered": guard_filtered,
                "surface_guard_note": guard_note,
                "vision_decision_mode": "isolated_batch" if use_isolated_batch else "montage",
                "decision_protocol": (
                    "two_step_surface_precheck" if enable_surface_precheck else "one_step_joint"
                ),
                "surface_precheck_enabled": enable_surface_precheck,
                "isolated_option_paths": isolated_option_paths or [],
                "surface_isolated_option_paths": surface_isolated_option_paths or [],
            }

    except Exception as e:
        print(f"[Vision] Response processing failed ({type(e).__name__}).")
        return {
            "status": "error",
            "reason": f"System Error: {str(e)}",
            "analysis_matrix": [],
            "raw_chosen_ids_before_guard": [],
            "chosen_ids_after_guard": [],
            "surface_guard_filtered": False,
            "surface_guard_note": "",
            "vision_decision_mode": decision_mode,
            "decision_protocol": (
                "two_step_surface_precheck" if "enable_surface_precheck" not in locals()
                or enable_surface_precheck else "one_step_joint"
            ),
            "surface_precheck_enabled": (
                enable_surface_precheck if "enable_surface_precheck" in locals() else True
            ),
            "isolated_option_paths": isolated_option_paths or [],
            "surface_isolated_option_paths": surface_isolated_option_paths or [],
        }


def extract_features_from_image(base_node, candidates, vision_llm, overlay_url):
    """Extract visual evidence from the paired image montage."""

    legend_text = "\n".join([f"- Option {chr(65 + c['id'])} (ID {c['id']})" for c in candidates])

    prompt = PROMPT_FEATURE_EXTRACTION.format(legend_text=legend_text)

    messages = [
        HumanMessage(content=[
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": overlay_url}}
        ])
    ]

    try:
        _log.debug(f"\n      [Phase 1] Vision LLM extracting features for {len(candidates)} options...")
        res = vision_llm.invoke(messages).content.strip()
        _log.debug("[Phase 1] Feature extraction completed.")
        match = re.search(r'\{.*\}', res, re.DOTALL)
        if match:
            return match.group(0)
        return res
    except Exception as e:
        print(f"[Error] Feature extraction failed. {e}")
        return "{}"


def decide_best_from_features(base_node, text_llm, features_json_str, extra_rules_text):
    """Evaluate the extracted evidence using a text-only request."""
    prompt = PROMPT_LOGIC_DECISION.format(features_json_str=features_json_str, extra_rules_text=extra_rules_text)

    try:
        _log.debug("      [Phase 2] Text LLM making logical decision...")
        res = text_llm.invoke([HumanMessage(content=prompt)]).content.strip()
        _log.debug("[Phase 2] Decision completed.")
        match = re.search(r'\{.*\}', res, re.DOTALL)
        if match:
            data = json.loads(match.group(0))
            return data.get("chosen_id"), data.get("reason", "No reason provided.")
        return None, "Parse error"
    except Exception as e:
        print(f"[Error] Decision failed. {e}")
        return None, str(e)
