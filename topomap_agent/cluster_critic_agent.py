import json
import os
import re
from datetime import datetime
from typing import Any, Dict, List, Optional

from langchain.agents import AgentType, Tool, initialize_agent
from langchain.memory import ConversationSummaryMemory
from langchain_core.messages import HumanMessage, SystemMessage

from utils.make_url import ensure_timedelta, make_image_url
from utils.read_config import load_from_config, save_to_config


CLUSTER_CRITIC_RUNTIME_KEY = "CLUSTER_CRITIC_RUNTIME_BUNDLE_CURRENT"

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

_VISUAL_STAGE_ALIASES = {
    "candidate": "final",
    "postprocessed": "final",
    "final": "final",
    "suppressed": "suppressed",
    "delete": "delete",
}

_VISUAL_STAGE_LABEL_PREFIX = {
    "final": "F",
    "suppressed": "S",
    "delete": "D",
    "raw": "R",
}

_VISUAL_STAGE_LINESTYLES = {
    "final": "solid",
    "suppressed": "dashed",
    "delete": "dotted",
    "raw": "solid",
}

_VISUAL_STAGE_MEANINGS = {
    "candidate": "raw worker proposal under critic-only review",
    "final": "postprocessed proposal currently kept before critic review",
    "suppressed": "proposal suppressed by deterministic cluster post-processing",
    "delete": "recommended deletion of an original existing map edge",
    "raw": "raw candidate proposal, shown for reference in JSON only",
}

CLUSTER_CRITIC_SYSTEM_PROMPT = """
You are a cluster-level road-map solution critic.

You do not choose one candidate point in isolation. You review the whole cluster
solution after candidate generation and deterministic post-processing.

Your job is to arbitrate between recall and precision:
- keep proposals that are needed and supported,
- reject proposals that make the cluster worse,
- restore suppressed proposals when post-processing appears too conservative,
- accept or reject original-edge deletion recommendations,
- request a retry only when the candidate set is structurally insufficient.

Judge the final cluster solution, not just individual proposal geometry.
Use the structured bundle, post-processing actions, trajectory/flow summaries,
visual reasoning text, and any artifact paths listed in the input.
Pay special attention to the complete road relationship inside the cluster:
- whether two candidate links are reverse duplicates of the same road relation,
- whether a candidate creates a redundant shortcut, small loop, or bad cross-link,
- whether removing one candidate breaks necessary local connectivity,
- whether a suppressed proposal is needed to preserve a coherent road structure,
- whether an original-edge deletion recommendation is consistent with the whole cluster.

Tool policy:
1. You may use ONLY the tool "Verify Cluster Solution".
2. Call "Verify Cluster Solution" exactly once before giving your verdict.
3. Treat the tool Observation as primary evidence.
4. This runtime is a LangChain ReAct agent. For tool calls, NEVER output a bare JSON object.
5. Tool calls MUST use exactly this shape:
   Thought: I need to inspect the cluster bundle and overview evidence.
   Action:
   ```json
   {"action": "Verify Cluster Solution", "action_input": "CLUSTER_CRITIC_RUNTIME_BUNDLE_CURRENT"}
   ```
6. The literal line "Action:" must appear before the JSON code block.

Output policy:
1. After the tool Observation is available, your final response MUST use exactly this two-line prefix structure:
   Thought: I have inspected the verified cluster evidence and can now decide.
   Final Answer: {<strict JSON>}
2. The JSON body must be strict JSON only (no markdown/code fences/comments).
3. Do not output any extra text after the Final Answer line.
4. A bare JSON object is valid only after the literal "Final Answer:" prefix.
"""


CLUSTER_CRITIC_OUTPUT_SCHEMA = {
    "cluster_id": "string",
    "cluster_verdict": "ACCEPT | REVISE | RETRY",
    "accepted_proposal_ids": ["final_0"],
    "rejected_proposal_ids": ["final_1"],
    "restored_suppressed_ids": ["suppressed_0"],
    "accepted_original_edge_delete_ids": ["delete_0"],
    "rejected_original_edge_delete_ids": ["delete_1"],
    "needs_retry": False,
    "retry_instruction": "string or empty",
    "reflection_hint": "string or empty",
    "reason": "short explanation",
}


_REPORT_KEYS = (
    "turn_angle",
    "flow_deviation",
    "trajectory_support_verdict",
    "trajectory_support_reason",
    "flow_support_ratio_effective",
    "flow_borrowed_support_risk",
    "flow_borrowed_support_reason",
    "flow_support_coverage_ratio",
    "flow_support_verified_ratio",
    "flow_reliability",
    "coverage_ratio_along_candidate",
    "verified_support_ratio",
    "risk_level",
)


def _truncate_text(value: Any, limit: int = 1200) -> str:
    text = str(value or "")
    if len(text) <= limit:
        return text
    return text[:limit] + "...[truncated]"


def _ensure_list(value: Any) -> List[Any]:
    return value if isinstance(value, list) else []


def _visual_label(stage: str, index: int) -> str:
    normalized_stage = _VISUAL_STAGE_ALIASES.get(str(stage), str(stage))
    return f"{_VISUAL_STAGE_LABEL_PREFIX.get(normalized_stage, '?')}{int(index)}"


def _critic_item_visual_style(stage: str, visual_id: str, color_index: int, visual_label: str) -> Dict[str, Any]:
    normalized_stage = _VISUAL_STAGE_ALIASES.get(str(stage), str(stage))
    color = CLUSTER_CRITIC_COLOR_PALETTE[int(color_index) % len(CLUSTER_CRITIC_COLOR_PALETTE)]
    return {
        "visual_label": str(visual_label),
        "color": color,
        "linestyle": _VISUAL_STAGE_LINESTYLES.get(normalized_stage, "solid"),
        "linewidth": 3.0,
        "meaning": _VISUAL_STAGE_MEANINGS.get(str(stage), _VISUAL_STAGE_MEANINGS.get(normalized_stage, "")),
        "color_meaning": f"unique color assigned to {visual_id} in the critic overview image",
    }


def _history_items(key: str, cluster_id: str) -> List[Dict[str, Any]]:
    history = load_from_config(key, {})
    if isinstance(history, dict):
        return _ensure_list(history.get(str(cluster_id), []))
    if isinstance(history, list):
        return [item for item in history if str(item.get("cluster_id", cluster_id)) == str(cluster_id)]
    return []


def _summary_for_cluster(cluster_id: str) -> Dict[str, Any]:
    history = load_from_config("CLUSTER_CONSOLIDATION_SUMMARY", {})
    if isinstance(history, dict):
        item = history.get(str(cluster_id), {})
        return item if isinstance(item, dict) else {}
    return {}


def _compact_report(report: Any) -> Dict[str, Any]:
    if not isinstance(report, dict):
        return {}
    compact = {}
    for key in _REPORT_KEYS:
        if key in report:
            compact[key] = report.get(key)
    return compact


def _compact_proposal(
        proposal: Dict[str, Any],
        proposal_id: str,
        stage: str,
        source_index: int,
) -> Dict[str, Any]:
    out = {
        "proposal_id": proposal_id,
        "stage": stage,
        "source_index": int(source_index),
    }
    for key in (
            "cluster_id",
            "base_node",
            "target_node",
            "base_type",
            "proposal_type",
            "candidate_origin",
            "suggested_action_input",
            "source_links",
            "cluster_virtual_redundancy_reason",
            "cluster_parallel_bridge_veto_reason",
            "suppressed_by",
            "suppressed_reason",
    ):
        if key in proposal:
            out[key] = proposal.get(key)

    if "visual_reasoning" in proposal:
        out["visual_reasoning"] = _truncate_text(proposal.get("visual_reasoning"), limit=1200)

    report = (
            proposal.get("flow_report")
            or proposal.get("report")
            or proposal.get("virtual_link_info")
            or {}
    )
    compact_report = _compact_report(report)
    if compact_report:
        out["evidence_report"] = compact_report

    flags = proposal.get("postprocess_flags")
    if flags:
        out["postprocess_flags"] = flags
    return out


def _assign_bundle_visual_styles(bundle: Dict[str, Any]) -> None:
    color_index = 0
    candidate_stage = (
        "candidate"
        if bundle.get("postprocess_summary", {}).get("postprocess_skipped")
        else "final"
    )
    for stage_key, id_key, stage_name in (
            ("postprocessed_proposals", "proposal_id", candidate_stage),
            ("suppressed_proposals", "proposal_id", "suppressed"),
            ("original_edge_deletion_recommendations", "delete_id", "delete"),
    ):
        for item in bundle.get(stage_key, []) or []:
            if not isinstance(item, dict):
                continue
            visual_id = str(item.get(id_key, f"{stage_name}_{color_index}"))
            source_index = item.get("source_index", color_index)
            if stage_name == "delete":
                source_index = visual_id.rsplit("_", 1)[-1] if "_" in visual_id else source_index
            try:
                label_index = int(source_index)
            except (TypeError, ValueError):
                label_index = color_index
            style = _critic_item_visual_style(
                stage_name,
                visual_id,
                color_index,
                _visual_label(_VISUAL_STAGE_ALIASES.get(stage_name, stage_name), label_index),
            )
            item["visual_label"] = style["visual_label"]
            item["visual_style"] = style
            color_index += 1


def _extract_original_edge_deletions(summary: Dict[str, Any]) -> List[Dict[str, Any]]:
    deletions = []
    direct = summary.get("delete_original_edges", [])
    if isinstance(direct, list):
        deletions.extend(direct)

    for action in summary.get("small_structure_actions", []) or []:
        if not isinstance(action, dict):
            continue
        removed_edges = action.get("removed_original_edges", [])
        if isinstance(removed_edges, list):
            for record in removed_edges:
                if isinstance(record, dict):
                    item = dict(record)
                    item.setdefault("action_resolution", action.get("resolution"))
                    deletions.append(item)

    seen = set()
    compact = []
    for idx, record in enumerate(deletions):
        if not isinstance(record, dict):
            continue
        key = json.dumps(
            {
                "fid": record.get("fid"),
                "edge_key": record.get("edge_key"),
                "coords": record.get("coords"),
                "u": record.get("u"),
                "v": record.get("v"),
            },
            sort_keys=True,
            ensure_ascii=False,
        )
        if key in seen:
            continue
        seen.add(key)
        compact.append(_compact_delete_record(record, f"delete_{len(compact)}"))
    return compact


def _compact_delete_record(record: Dict[str, Any], delete_id: str) -> Dict[str, Any]:
    out = {
        "delete_id": delete_id,
    }
    for key in (
            "fid",
            "edge_key",
            "u",
            "v",
            "coords",
            "type",
            "id",
            "length_m",
            "delete_reason",
            "action_resolution",
            "virtual_proposal_idx",
            "coverage",
            "angle_gap_deg",
            "lateral_gap_m",
            "axis_overlap_ratio",
    ):
        if key in record:
            out[key] = record.get(key)
    return out


def _compact_summary(summary: Dict[str, Any]) -> Dict[str, Any]:
    out = {}
    for key in (
            "cluster_id",
            "raw_count",
            "final_count",
            "removed_count",
            "intersection_split_added_count",
            "road_intersection_split_added_count",
    ):
        if key in summary:
            out[key] = summary.get(key)

    actions = summary.get("small_structure_actions", [])
    if isinstance(actions, list):
        out["postprocess_action_count"] = len(actions)
        out["postprocess_actions"] = [
            {
                "resolution": item.get("resolution"),
                "strategy": item.get("strategy"),
                "cycle_area_m2": item.get("cycle_area_m2"),
                "removed_actions": item.get("removed_actions", []),
                "removed_original_edge_count": len(item.get("removed_original_edges", []) or []),
            }
            for item in actions
            if isinstance(item, dict)
        ][:40]
    return out


class ClusterCriticAgent:
    """
    Cluster-solution critic used after deterministic cluster post-processing.

    It builds a cluster-level review bundle, asks an LLM to arbitrate the final
    solution, and converts ACCEPT/REVISE/RETRY into proposals for the main flow.
    """

    def __init__(self, llm, archive_outputs: bool = True, verbose: bool = True):
        self.llm = llm
        self.archive_outputs = bool(archive_outputs)
        self.verbose = bool(verbose)
        self.memory = ConversationSummaryMemory(llm=self.llm)
        self.agent = initialize_agent(
            tools=[
                Tool(
                    name="Verify Cluster Solution",
                    description=(
                        "Read and verify the current cluster-level review bundle. "
                        f"Input must be exactly {CLUSTER_CRITIC_RUNTIME_KEY}."
                    ),
                    func=self._verify_cluster_solution,
                )
            ],
            llm=self.llm,
            agent=AgentType.CHAT_ZERO_SHOT_REACT_DESCRIPTION,
            verbose=self.verbose,
            memory=self.memory,
            agent_kwargs={
                "system_message": SystemMessage(content=CLUSTER_CRITIC_SYSTEM_PROMPT),
            },
            handle_parsing_errors=(
                "Invalid ReAct format. For a tool call, use exactly: "
                "Thought: ... then Action: then a fenced json block with "
                '{"action": "Verify Cluster Solution", '
                f'"action_input": "{CLUSTER_CRITIC_RUNTIME_KEY}"'
                "}. For the verdict, use Final Answer: {...strict JSON...}."
            ),
            max_iterations=5,
            early_stopping_method="generate",
        )

    def build_cluster_bundle(
            self,
            cluster_id: str,
            raw_proposals: Optional[List[Dict[str, Any]]] = None,
            final_proposals: Optional[List[Dict[str, Any]]] = None,
            suppressed_proposals: Optional[List[Dict[str, Any]]] = None,
            summary: Optional[Dict[str, Any]] = None,
            artifact_paths: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        cluster_id = str(cluster_id)
        raw_items = raw_proposals if raw_proposals is not None else _history_items("CLUSTER_RAW_PROPOSALS", cluster_id)
        final_items = final_proposals if final_proposals is not None else _history_items("CLUSTER_FINAL_PROPOSALS", cluster_id)
        suppressed_items = (
            suppressed_proposals
            if suppressed_proposals is not None
            else _history_items("CLUSTER_SUPPRESSED_PROPOSALS", cluster_id)
        )
        summary_item = summary if summary is not None else _summary_for_cluster(cluster_id)

        base_nodes = load_from_config("BASENODES_CLUSTER", {})
        cluster_nodes = base_nodes.get(cluster_id, []) if isinstance(base_nodes, dict) else []
        postprocess_skipped = bool(summary_item.get("postprocess_skipped"))
        candidate_stage = "candidate" if postprocess_skipped else "postprocessed"

        bundle = {
            "cluster_id": cluster_id,
            "base_node_count": len(cluster_nodes) if isinstance(cluster_nodes, list) else 0,
            "raw_proposals": [
                _compact_proposal(item, f"raw_{idx}", "raw", idx)
                for idx, item in enumerate(_ensure_list(raw_items))
                if isinstance(item, dict)
            ],
            "postprocessed_proposals": [
                _compact_proposal(item, f"final_{idx}", candidate_stage, idx)
                for idx, item in enumerate(_ensure_list(final_items))
                if isinstance(item, dict)
            ],
            "suppressed_proposals": [
                _compact_proposal(item, f"suppressed_{idx}", "suppressed", idx)
                for idx, item in enumerate(_ensure_list(suppressed_items))
                if isinstance(item, dict)
            ],
            "original_edge_deletion_recommendations": _extract_original_edge_deletions(summary_item),
            "postprocess_summary": _compact_summary(summary_item),
            "artifact_paths": artifact_paths or self.discover_cluster_artifacts(cluster_id),
        }
        bundle["counts"] = {
            "raw": len(bundle["raw_proposals"]),
            "postprocessed": len(bundle["postprocessed_proposals"]),
            "suppressed": len(bundle["suppressed_proposals"]),
            "original_edge_deletions": len(bundle["original_edge_deletion_recommendations"]),
        }
        _assign_bundle_visual_styles(bundle)
        return bundle

    def evaluate_cluster_solution(
            self,
            cluster_id: str,
            bundle: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        review_bundle = bundle or self.build_cluster_bundle(cluster_id)
        save_to_config(CLUSTER_CRITIC_RUNTIME_KEY, review_bundle)
        save_to_config("CURRENT_CLUSTER_CRITIC_RUNTIME_KEY", CLUSTER_CRITIC_RUNTIME_KEY)
        save_to_config("CURRENT_CLUSTER_CRITIC_RUNTIME_CLUSTER_ID", str(cluster_id))
        prompt = self._build_review_prompt(review_bundle)

        self._archive_json(review_bundle["cluster_id"], "input_bundle", review_bundle)
        try:
            content = self.agent.run(prompt)
            self._archive_json(
                review_bundle["cluster_id"],
                "raw_agent_response",
                {"response": str(content)},
            )
            parsed = self._parse_json_response(str(content))
        except Exception as exc:
            parsed = {
                "cluster_id": str(cluster_id),
                "cluster_verdict": "RETRY",
                "accepted_proposal_ids": [],
                "rejected_proposal_ids": [],
                "restored_suppressed_ids": [],
                "accepted_original_edge_delete_ids": [],
                "rejected_original_edge_delete_ids": [],
                "needs_retry": True,
                "retry_instruction": "Cluster critic failed; retry or inspect manually.",
                "reflection_hint": str(exc),
                "reason": f"Cluster critic execution failed: {exc}",
            }

        normalized = self._normalize_result(str(cluster_id), parsed)
        self._archive_json(review_bundle["cluster_id"], "critic_result", normalized)
        return normalized

    def review_cluster_solution(self, cluster_id: str) -> Dict[str, Any]:
        bundle = self.build_cluster_bundle(str(cluster_id))
        result = self.evaluate_cluster_solution(str(cluster_id), bundle=bundle)
        self._save_cluster_result(str(cluster_id), result)
        self._apply_deletion_decisions(str(cluster_id), result)
        selected_proposals = self.select_reviewed_proposals(str(cluster_id), result)
        verdict = str(result.get("cluster_verdict", "RETRY")).upper()
        needs_retry = bool(result.get("needs_retry", verdict == "RETRY"))
        return {
            "result": result,
            "selected_proposals": selected_proposals,
            "accepted": verdict in {"ACCEPT", "REVISE"} and not needs_retry,
            "verdict": verdict,
            "needs_retry": needs_retry,
            "message": (
                result.get("retry_instruction")
                or result.get("reflection_hint")
                or result.get("reason")
                or "Cluster critic requested a retry."
            ),
        }

    def select_reviewed_proposals(
            self,
            cluster_id: str,
            review_result: Dict[str, Any],
    ) -> List[Dict[str, Any]]:
        cluster_id = str(cluster_id)
        final_proposals = _history_items("CLUSTER_FINAL_PROPOSALS", cluster_id)
        suppressed_proposals = _history_items("CLUSTER_SUPPRESSED_PROPOSALS", cluster_id)

        verdict = str(review_result.get("cluster_verdict", "RETRY")).upper()
        accepted_ids = {str(item) for item in _ensure_list(review_result.get("accepted_proposal_ids", []))}
        rejected_ids = {str(item) for item in _ensure_list(review_result.get("rejected_proposal_ids", []))}
        restored_ids = {str(item) for item in _ensure_list(review_result.get("restored_suppressed_ids", []))}

        selected = []
        if verdict == "ACCEPT" and not accepted_ids:
            selected.extend(final_proposals)
        else:
            for idx, proposal in enumerate(final_proposals):
                proposal_id = f"final_{idx}"
                if accepted_ids:
                    if proposal_id in accepted_ids:
                        selected.append(proposal)
                elif proposal_id not in rejected_ids:
                    selected.append(proposal)

        for idx, proposal in enumerate(suppressed_proposals):
            if f"suppressed_{idx}" in restored_ids:
                restored = dict(proposal)
                restored["restored_by_cluster_critic"] = True
                selected.append(restored)

        seen_actions = set()
        deduped = []
        for proposal in selected:
            action_key = proposal.get("suggested_action_input")
            if action_key and action_key in seen_actions:
                continue
            deduped.append(proposal)
            if action_key:
                seen_actions.add(action_key)
        return deduped

    def _save_cluster_result(self, cluster_id: str, result: Dict[str, Any]) -> None:
        history = load_from_config("CLUSTER_CRITIC_RESULTS", {})
        if not isinstance(history, dict):
            history = {}
        history[str(cluster_id)] = result
        save_to_config("CLUSTER_CRITIC_RESULTS", history)

    def _apply_deletion_decisions(self, cluster_id: str, result: Dict[str, Any]) -> None:
        summary_history = load_from_config("CLUSTER_CONSOLIDATION_SUMMARY", {})
        if not isinstance(summary_history, dict):
            return
        summary = summary_history.get(str(cluster_id))
        if not isinstance(summary, dict):
            return
        summary["cluster_critic_accepted_original_edge_delete_ids"] = (
            result.get("accepted_original_edge_delete_ids", []) or []
        )
        summary["cluster_critic_rejected_original_edge_delete_ids"] = (
            result.get("rejected_original_edge_delete_ids", []) or []
        )
        summary_history[str(cluster_id)] = summary
        save_to_config("CLUSTER_CONSOLIDATION_SUMMARY", summary_history)

    def discover_cluster_artifacts(self, cluster_id: str) -> Dict[str, Any]:
        output_dirs = load_from_config("EXP_OUTPUT_DIRS", {}) or {}
        clusters_root = output_dirs.get("clusters")
        if not clusters_root:
            return {}

        cluster_dir = os.path.join(str(clusters_root), f"cluster_{cluster_id}")
        if not os.path.isdir(cluster_dir):
            return {"cluster_dir": cluster_dir, "exists": False}

        files = sorted(os.listdir(cluster_dir))
        images = [os.path.join(cluster_dir, name) for name in files if name.endswith((".png", ".jpg", ".jpeg"))]
        overview_images = [
            path for path in images
            if "cluster_critic_overview" in os.path.basename(path)
        ]
        return {
            "cluster_dir": cluster_dir,
            "exists": True,
            "json": [os.path.join(cluster_dir, name) for name in files if name.endswith(".json")],
            "images": images,
                "visual_artifacts": {
                    "cluster_critic_overview": overview_images[-1] if overview_images else None,
                    "style_legend": {
                        "color_policy": (
                            "Each displayed candidate/delete item has a unique color. "
                            "Use each item's visual_style.color and visual_label to match the image to JSON ids."
                        ),
                        "stage_linestyles": _VISUAL_STAGE_LINESTYLES,
                        "color_palette": CLUSTER_CRITIC_COLOR_PALETTE,
                    },
                },
            "shapefiles": [os.path.join(cluster_dir, name) for name in files if name.endswith(".shp")],
        }

    def _build_review_prompt(self, bundle: Dict[str, Any]) -> str:
        counts = bundle.get("counts", {})
        return (
            "Review this cluster-level road-map modification bundle.\n\n"
            f"Cluster ID: {bundle.get('cluster_id')}\n"
            f"Runtime bundle key: {CLUSTER_CRITIC_RUNTIME_KEY}\n"
            f"Counts: {json.dumps(counts, ensure_ascii=False)}\n\n"
            "Instructions:\n"
            f"1. Call \"Verify Cluster Solution\" exactly once with action_input exactly \"{CLUSTER_CRITIC_RUNTIME_KEY}\".\n"
            "2. Use the tool Observation as the primary evidence bundle.\n"
            "3. Then decide ACCEPT, REVISE, or RETRY for the whole cluster solution.\n\n"
            "Branch note:\n"
            "- If postprocess_summary.postprocess_skipped is true, this is critic-only mode: "
            "the final_* ids are raw worker candidates under critic review, not deterministic postprocess output.\n"
            "- If postprocess_summary.postprocess_skipped is false or absent, final_* ids are deterministic postprocess output.\n\n"
            "Required tool-call format:\n"
            "Thought: I need to inspect the cluster bundle and overview evidence.\n"
            "Action:\n"
            "```json\n"
            f"{{\"action\": \"Verify Cluster Solution\", \"action_input\": \"{CLUSTER_CRITIC_RUNTIME_KEY}\"}}\n"
            "```\n\n"
            "Do not output a bare JSON action object. The line \"Action:\" and the json code fence are required.\n"
            "Do not use Final Answer until after the tool Observation is available.\n\n"
            "Decision guidance:\n"
            "- ACCEPT when the postprocessed solution is complete and low-risk.\n"
            "- REVISE when specific final proposals, suppressed proposals, or original-edge deletions should change.\n"
            "- RETRY only when the candidate set is insufficient and a new generation pass is needed.\n"
            "- Do not reject solely because post-processing suppressed a candidate; decide whether it should be restored.\n"
            "- Do not accept original-edge deletion recommendations unless the cluster-level evidence supports removing the edge.\n\n"
            "Cluster relationship guidance:\n"
            "- Use the overview image labels and visual_style fields to align each colored line with its proposal_id.\n"
            "- Each displayed item has its own visual_style.color; do not rely on category color alone.\n"
            "- Judge the whole cluster as a road structure, not isolated segment scores.\n"
            "- Prefer one coherent road relationship over duplicate reverse links or redundant alternatives.\n"
            "- Check whether deleting/suppressing a link would disconnect a necessary local relationship.\n\n"
            "Required JSON schema:\n"
            f"{json.dumps(CLUSTER_CRITIC_OUTPUT_SCHEMA, ensure_ascii=False, indent=2)}\n\n"
            "Hard constraints:\n"
            "- Use proposal ids exactly as shown by the tool, e.g. final_0 or suppressed_0.\n"
            "- Use original-edge delete ids exactly as shown by the tool, e.g. delete_0.\n"
            "- After Observation, final output MUST be exactly two lines before/including JSON:\n"
            "  Thought: I have inspected the verified cluster evidence and can now decide.\n"
            "  Final Answer: {...valid JSON...}"
        )

    def _verify_cluster_solution(self, runtime_key: str) -> str:
        key = str(runtime_key or "").strip() or CLUSTER_CRITIC_RUNTIME_KEY
        bundle = load_from_config(key, {})
        if not isinstance(bundle, dict) or not bundle:
            return json.dumps({
                "error": f"Cluster critic runtime bundle not found for key {key}.",
                "required_key": CLUSTER_CRITIC_RUNTIME_KEY,
            }, ensure_ascii=False)
        visual_report = self._inspect_cluster_overview_image(bundle)
        return json.dumps({
            "runtime_key": key,
            "evidence_policy": (
                "Use the cluster bundle and visual_overview_report as primary evidence. "
                "Align image labels such as final_0/delete_0 with matching ids in the bundle."
            ),
            "visual_style_legend": {
                "color_policy": (
                    "Colors identify individual displayed items, not only categories. "
                    "Read each item's visual_style.color and visual_label to match image lines to JSON ids."
                ),
                "stage_linestyles": _VISUAL_STAGE_LINESTYLES,
                "color_palette": CLUSTER_CRITIC_COLOR_PALETTE,
            },
            "visual_color_policy": (
                "Each displayed final/suppressed/delete item is assigned a unique color in its own visual_style. "
                "Match image lines to JSON by visual_label and visual_style.color."
            ),
            "visual_overview_report": visual_report,
            "cluster_bundle": bundle,
        }, ensure_ascii=False, indent=2)

    def _inspect_cluster_overview_image(self, bundle: Dict[str, Any]) -> Dict[str, Any]:
        overview_path = (
            bundle.get("artifact_paths", {})
            .get("visual_artifacts", {})
            .get("cluster_critic_overview")
        )
        if not overview_path:
            return {
                "available": False,
                "reason": "No cluster_critic_overview image was discovered.",
            }
        if not os.path.exists(overview_path):
            return {
                "available": False,
                "image_path": overview_path,
                "reason": "Overview image path does not exist.",
            }

        prompt = (
            "You are inspecting a labeled cluster-level road-map overview for a critic agent.\n"
            "The gray lines are existing road map edges. Every displayed candidate/delete item has "
            "its own unique color. Solid lines with F* labels are postprocessed proposals, dashed "
            "lines with S* labels are suppressed proposals, and dotted lines with D* labels are "
            "original-edge deletion recommendations. The side ID map translates compact labels to "
            "exact ids such as final_0, suppressed_0, and delete_0, and the JSON bundle repeats the "
            "same visual_label and visual_style.color for each item.\n\n"
            "Focus on the complete road relationship inside the cluster. Report:\n"
            "1. obvious duplicate/reverse proposal relationships,\n"
            "2. links that create redundant shortcuts, small loops, or cross-links,\n"
            "3. links that appear necessary for local connectivity,\n"
            "4. deletion recommendations that look inconsistent with the surrounding road structure.\n\n"
            "Use exact ids from the side ID map whenever possible. Keep the report concise."
        )
        try:
            image_url = make_image_url(
                overview_path,
                ensure_timedelta(3600),
                prefer="datauri|tos|minio|s3",
                datauri_max_bytes=5_000_000,
            )
            response = self.llm.invoke([
                HumanMessage(content=[
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": image_url}},
                ])
            ])
            return {
                "available": True,
                "image_path": overview_path,
                "llm_input_image_path": overview_path,
                "report": str(getattr(response, "content", response)),
            }
        except Exception as exc:
            return {
                "available": False,
                "image_path": overview_path,
                "reason": f"Vision overview inspection failed: {exc}",
            }

    def _parse_json_response(self, content: str) -> Dict[str, Any]:
        text = content.strip()
        if text.startswith("```"):
            text = re.sub(r"^```(?:json)?\s*", "", text)
            text = re.sub(r"\s*```$", "", text)
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            match = re.search(r"\{.*\}", text, re.DOTALL)
            if not match:
                raise
            return json.loads(match.group(0))

    def _normalize_result(self, cluster_id: str, result: Dict[str, Any]) -> Dict[str, Any]:
        if not isinstance(result, dict):
            result = {}
        verdict = str(result.get("cluster_verdict", "RETRY")).upper()
        if verdict not in {"ACCEPT", "REVISE", "RETRY"}:
            verdict = "RETRY"

        normalized = {
            "cluster_id": str(result.get("cluster_id", cluster_id)),
            "cluster_verdict": verdict,
            "accepted_proposal_ids": _ensure_list(result.get("accepted_proposal_ids", [])),
            "rejected_proposal_ids": _ensure_list(result.get("rejected_proposal_ids", [])),
            "restored_suppressed_ids": _ensure_list(result.get("restored_suppressed_ids", [])),
            "accepted_original_edge_delete_ids": _ensure_list(result.get("accepted_original_edge_delete_ids", [])),
            "rejected_original_edge_delete_ids": _ensure_list(result.get("rejected_original_edge_delete_ids", [])),
            "needs_retry": bool(result.get("needs_retry", verdict == "RETRY")),
            "retry_instruction": str(result.get("retry_instruction", "")),
            "reflection_hint": str(result.get("reflection_hint", "")),
            "reason": str(result.get("reason", "")),
        }
        return normalized

    def _archive_json(self, cluster_id: str, label: str, payload: Dict[str, Any]) -> None:
        if not self.archive_outputs:
            return
        try:
            output_dirs = load_from_config("EXP_OUTPUT_DIRS", {}) or {}
            logs_dir = output_dirs.get("logs")
            if not logs_dir:
                exp_output_dir = load_from_config("EXP_OUTPUT_DIR", "./topomap_environment/output")
                logs_dir = os.path.join(str(exp_output_dir), "05_logs")
            os.makedirs(logs_dir, exist_ok=True)

            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            path = os.path.join(logs_dir, f"cluster_critic_{cluster_id}_{label}_{ts}.json")
            with open(path, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, indent=2)
        except Exception:
            pass
