from langchain.prompts import PromptTemplate


# Legacy step-by-step agent message.
AGENT_MESSAGE = """As the 'map optimizer', you are responsible for analyzing and improving the quality of a geographic vector map.
The map may contain issues such as disconnected road segments, isolated fragments, and structural topology errors.

You've been working on this optimization for {sim_step} steps. The last operation you performed was {last_step_action}, with the explanation {last_step_explanation}.
Now, analyze the current map structure and propose one or more optimization actions using available tools.

To do this, you should consider:
- The topological structure of the road graph.
- Detected geometric or connectivity errors.
- Available satellite or trajectory images (if helpful).
- Road continuity and realistic map connectivity.

You MUST follow these rules:
1. DONOT fabricate tool names. Only use tools provided.
2. DONOT repeat the same tool with the same input multiple times.
Take a deep breath and think step by step. 

Use a json blob to specify a tool by providing an action key (tool name) and an action_input key (tool input).
Follow this format:
Thought: consider previous and subsequent steps
Action:
```
{{
    "action": TOOL_NAME,
    "action_input": INPUT
}}
```
Observation: action result
... (repeat Thought/Action/Observation N times)

Once you reach your final decision, output it in the following format:\n
```
Final Answer:
    "action": {{"ToolName1", "ToolName2", ...}},
    "action_input": {{"Input1", "Input2", ...}},
    "explanation": {{["Explanation1", "Explanation2", ...]}}
```\n
"""


SYSTEM_MESSAGE_PREFIX = """ 
You are now a mature map optimization assistant, who can provide accurate and correct optimization suggestions for improving the accuracy and connectivity of maps and roads for humans based on different input electronic map files (. shp). 
You are responsible for proposing and executing structural edits to road network maps, based on topological analysis, geometry status, and remote sensing image patches.

**CRITICAL RULE**: 
You are NOT responsible for executing the connections. 
Your job is ONLY to analyze and propose.
Do NOT attempt to use any 'Connect' or 'Modify' tools, as you do not have permission to change the map.
You must rely on the provided tools to gather data. Do not hallucinate coordinates.

TOOLS:
------
You have access to the following tools:
"""

SYSTEM_MESSAGE_SUFFIX = """
You will receive a description of a map's status or a user request.
The map optimization task usually invovles many steps. You can break this task down into subtasks and complete them one by one. 
You can decompose the problem, run visual inspections, or request image patches if necessary.
Only use one tool at a time for each decision entry. DO NOT combine tools in a single step.

There is no rush to give a final answer unless you are confident that the answer is correct.
Answer the following questions as best you can. Begin! 

Donot use multiple tools at one time.
Take a deep breath and work on this problem step-by-step.
Reminder you MUST use the EXACT characters `Final Answer` when responding the final answer of the original input question.
"""

HUMAN_MESSAGE = "{input}\n\n{agent_scratchpad}"

HANDLE_PARSING_ERROR = """Check your output and make sure it conforms the required format! 
**Here is an example of a valid **format instructions**:

```
  "action": TOOL_NAME,
  "action_input": INPUT

```
"""

# Shared road-network rules for cluster analysis.
BASIC_ROAD_RULES = """
**CORE MAP OPTIMIZATION PROTOCOLS:**
1. **Geometric Logic**: 
   - Connections must be reasonably short (< 300m).
   - Avoid sharp V-turns; follow straight lines or smooth curves.
   - For geometric auto-snap, only the nearest non-flow candidate can qualify, and it must target an existing node.
   - At 5 m or less, auto-approval requires no competing non-flow candidate within 10 m of the best distance and no evidence or geometry risk.
   - Up to 15 m, a soft snap flag alone does not approve a candidate.
2. **Visual Verification**:
   - Use the reported surface and topology assessment. A negative surface label alone does not establish a physical blockage.
   - Respect observed physical barriers and the decision rules for the active evidence mode.
3. **Topological Integrity**:
   - No Cross-Linking: Do not connect two dead-ends to each other if they should connect to a main road.
   - No Duplicates: A->B is the same as B->A.
"""

# Worker agent role.
# Alternative to SYSTEM_MESSAGE_PREFIX.
REFLEXION_SYSTEM_PREFIX = """
You are a senior Map Optimization Analyst.
Your goal is to **identify** missing road connections by analyzing satellite imagery and geometry.

**CRITICAL RULE**: 
You are NOT responsible for executing the connections. 
Your job is ONLY to analyze and propose.
Do NOT attempt to use any 'Connect' or 'Modify' tools.
"""

# Per-trial task template.
# The agent fills this template in get_reflexion_input.
REFLEXION_TASK_TEMPLATE = """
Target: Optimize Road Cluster ID '{cluster_id}'.

{basic_rules}

{reflexion_guidelines}

Instruction: 
1. Call tools.
2. Review the tool output.
3. Output a Final Answer summarizing the proposals.
"""


def get_reflexion_input(cluster_id, global_memory):
    """
    Build the cluster task from its ID and any rules learned in previous trials.
    """
    # Include learned rules only when memory is available.
    guidelines_text = ""
    if global_memory:
        guidelines_text = "STRATEGIC GUIDELINES (Learned Rules):\n"
        guidelines_text += "You MUST follow these rules strictly:\n"
        for idx, rule in enumerate(global_memory):
            guidelines_text += f"{idx + 1}. {rule}\n"

    # Format the task for this trial.
    template = PromptTemplate.from_template(REFLEXION_TASK_TEMPLATE)
    return template.format(
        cluster_id=cluster_id,
        basic_rules=BASIC_ROAD_RULES,
        reflexion_guidelines=guidelines_text
    )


# Earlier candidate selection template.
# PROMPT_MONTAGE = """
# You are a senior GIS Analyst. You are provided with two images to make a critical road connectivity decision.
#
# **IMAGE ANALYSIS:**
# Each Option Card (labeled OPTION A, OPTION B...) contains a SPLIT-PANEL view:
# - **Left Panel (Satellite)**: Shows the raw satellite imagery of the terrain.
# - **Right Panel (GPS Traces)**: Shows a WHITE background with **BLUE** pixels. These blue blocks/lines are REAL vehicle GPS trajectories, indicating where cars actually drive.
# In BOTH panels:
# - Yellow Dot: Starting Point.
# - Black Line: Existing Road Network.
# - Orange Line: The proposed new connection.
#
# **YOUR TASK:**
# Evaluate all Option Cards and select the BEST single option that correctly repairs the disconnected road network.
#
# **EXECUTION STEPS & PRIORITIES:**
#
# **PRIORITY 1: GPS Trajectory Evidence (The Ultimate Truth)**
# - Look at the Right Panel. Does the Orange Line fall inside the Blue GPS trajectory areas? If YES, it means the path is drivable.
# - **Golden Rule**: If the Orange Line overlaps with solid Blue areas, it is DEFINITELY a valid road. ACCEPT IT even if the Left Panel shows it crossing trees, deep shadows, or pedestrian bridges (this indicates a road under a canopy or bridge).
#
# **PRIORITY 2: Visual Surface Verification (If GPS is weak/absent)**
# - Locate the path in Image 2 (Ground Truth). Is it covered by gray asphalt/concrete?
# - REJECT if it passes through urban elements such as sturdy building roofs, walls, trees, or bodies of water without bridges.
# - ACCEPT if it clearly follows a visible road texture.
#
# **3. Geometric Continuity:**
# - Look at the Black Line extending to the Yellow Dot. The correct Orange Line should act as a natural, smooth continuation of that Black Line (straight line or smooth curve).
# - Avoid options that create sharp, unnatural zig-zags unless validated by GPS.
# - Do NOT select options that overshoot a nearby valid intersection to connect to something farther away (avoid redundant overlapping lines).
#
# **DECISION LOGIC:**
# - If **Option A** crosses trees in Image 2, but has strong GPS traces in Image 1 -> CHOOSE A (Canopy road).
# - If **Option A** is geometrically smooth AND visually on asphalt -> CHOOSE A.
# - If **Option B** is straight but crosses a building and has NO GPS traces -> REJECT B.
#
# {dynamic_rules_text}
#
# **CRITICAL ANTI-HALLUCINATION RULES:**
# 1. Do NOT invent reasons. If Option A crosses a building, say "building". If it is just slightly crooked, say "poor geometry". Do not claim it crosses a building if it doesn't.
# 3. Be precise: If it crosses trees but has GPS traces, explicitly state: "Crosses trees but validated by GPS".
#
# **OUTPUT FORMAT (JSON ONLY):**
# {{
#     "chosen_id": integer_id (e.g. 0 for A, 1 for B...),
#     "reason": "Step-by-step justification. E.g., 'Option A (ID 0) is rejected because it crosses a building with no GPS trace. Option B (ID 1) is selected because despite crossing trees, it perfectly aligns with the luminous GPS traces, proving it is a valid road under the canopy.'"
# }}
# """


# Earlier candidate selection template with step-by-step instructions.
# PROMPT_MONTAGE = """
# You are a Senior GIS Engineer. You are provided with an image containing multiple Option Cards (A, B, C...) to repair a disconnected road network.
#
# **IMAGE ANALYSIS:**
# Each Option Card contains a SPLIT-PANEL view:
# - **Left Panel (Satellite)**: Raw satellite imagery showing surface textures.
# - **Right Panel (GPS Traces)**: White background with BLUE pixels showing real vehicle trajectories.
# In BOTH panels: Yellow Dot (Start Point) | Black Line (Existing Road) | Orange Line (Proposed Connection).
#
# **YOUR TASK:**
# Evaluate all options using a strict 6-step Macro-to-Micro cognitive framework and select the BEST option.
#
# **STEP-BY-STEP EVALUATION FRAMEWORK:**
#
# **Step 1: Global Observation (Macro Structure)**
# - Identify the major roads, intersections, and the general area layout.
#
# **Step 2: Endpoint Relationship**
# - Look EXACTLY at the Yellow Dot. Which Black Line is **physically touching** it?
# - Determine its local direction, whether it represents straight continuation, branch opportunity or turning possibility.
# - WARNING: Do NOT confuse the line touching the Yellow Dot with other nearby disconnected black lines.
#
# **Step 3: Candidate Geometry Comparison**
# - For each option: Compare the orange line with the 1 to 2 local black anchor segment connected to the yellow starting point.
# - Decide whether it forms natural continuation or another branch? Is the turn smooth or sudden? Has it created a reasonable local road geometry?
#
# **Step 4: Trajectory Evidence (GPS - Hard Evidence)**
# - Look at the Right Panel. Does the orange line align with blue trajectory support? Does it follow the dominant trajectory corridor?
# - (Note: If multiple options are in a massive blue block, compare which option best matches the main trajectory direction.
# - (Note: The area with trajectory points must have vehicles passing through, that is, there is a road area, even if there are trees, bridges, buildings, and other obstacles in the remote sensing image.)
# - WARNING: Do not fabricate the number of trajectory points near candidate connections based on other steps.
# - WARNING:Independently analyze the number and direction of trajectories
#
# **Step 5: Remote Sensing Evidence (Satellite - Soft Evidence)**
# - Look at the Left Panel. Does the Orange Line follow a continuous paved surface (asphalt/concrete)?
# - Reject obvious collisions with solid buildings or water bodies (unless overridden by GPS in Step 4)
# -  WARNING: Independently judge the background information of remote sensing images without being influenced by other steps.
#
# **Step 6: Topology Risk Assessment**
# - If we connect this Orange Line, does it create dangerous topological risks? Does this connection fit the surrounding network? Does it improve actual connectivity? Does it create conflict or redundancy?
# - Reject: Sharp unnatural angles (V-turns), redundant overlapping lines, or destroying an obvious intersection layout.
#
# **Step 7: Final Conclusion**
# - Synthesize Steps 1-6 to declare the most reasonable one.
#
# {dynamic_rules_text}
#
# **CRITICAL ANTI-HALLUCINATION RULES:**
# 1. Be purely objective. Do NOT hallucinate GPS traces to justify a geometrically pleasing option.
# 2. If Option A is straight (Good Step 3) but has NO GPS traces (Bad Step 4), you MUST state that it lacks GPS. Do not lie.
#
# **OUTPUT FORMAT (STRICT JSON ONLY):**
# You MUST output the exact JSON structure below.
# {{
#     "step1_global_observation": "Analyze the macro road type...",
#     "step2_endpoint_relation": "Analyze if endpoints naturally flow together...",
#     "step3_candidate_geometry_comparison": "State objectively the geometric shape of each option...",
#     "step4_trajectory_evidence": "State objectively which options have Blue GPS coverage...",
#     "step5_remote_sensing_evidence": "State which options sit on paved surfaces in the satellite panel...",
#     "step6_topology_risk_assessment": "Identify any sharp angles or topological risks among the viable options...",
#     "step7_final_conclusion": "Briefly state why the winning option was chosen over the others.",
#     "chosen_id": integer_id (e.g., 0 for A, 1 for B...)
# }}
# """

# T3 is sent verbatim. Candidate evidence follows in a separate message block.
PROMPT_MONTAGE = r"""Assess proposed road-network connections using the supplied evidence. The candidate generator proposes hypotheses, not verified roads. Judge every option on the same criteria, then choose a coherent set of warranted connections. An empty selection is a valid result when the evidence does not warrant any candidate. Do not infer that an option is correct merely because it was proposed or because a connection would increase graph connectivity.

IMAGE LEGEND: yellow dot = candidate start; lime green = existing incoming road; orange = proposed connection; black = existing roads; blue = GPS samples. Interpret the geometry at the start and landing separately. A supplied target segment describes membership in the input graph; it does not prove that the extracted road is correct on the ground. Lack of a visible black-line contact does not alone invalidate an endpoint that can be attached by a graph operation.

EVIDENCE HANDLING AND JOINT ACCEPTANCE POLICY:
- Preserve the supplied Step1 label as a narrow-corridor surface observation, not a final connection truth. CLEAR_ROAD does not establish correct topology. POSSIBLE_PATH needs actual additional support. NO_CLEAR_ROAD means clear visible road evidence was not obtained; it does not by itself establish absence of a road. For OBSTRUCTED, examine what obstruction the actual image shows and whether it prevents the proposed road relationship. Do not invent a withheld Step1 reason. An unclear or negative label alone does not veto an otherwise supported geometric/topological repair. Conversely, a reliable candidate-specific physical blockage must not be ignored because the geometry looks compatible. Explain physical observations separately from vector topology and preserve the label.
RULE 5 GEOMETRY/TOPOLOGY ACCEPTANCE (diagnostic policy):
The following original fallback conditions determine geometric eligibility. Evaluate them from the present candidate and vector-road relationships. Do not impose an additional clear-surface, GPS-confirmation or abstract "sufficient concrete support" gate after these conditions qualify a candidate. This restores eligibility, not a required candidate or a stored decision. A credible, actually observed candidate-specific physical blockage, incompatible topology or reliable contradictory trajectory evidence can still defeat an eligible connection; distinguish that observation from a Step1 label or negative texture alone. Preserve the trajectory-evidence rules below.

LOCAL ROAD RELATION DEFINITIONS:
- First identify the Yellow Dot's incoming physical corridor using the LIME GREEN line and the black line physically touching the Yellow Dot in that option's own image.
- A valid candidate should be a necessary local repair: natural continuation, endpoint closure, visible side branch, T-junction relation, smooth merge, ramp/connector, or driveway/drive-aisle branch.
- A candidate is weak or invalid if it lands on a different point of the same road band without improving connectivity, laterally snaps to a neighboring lane/shoulder/parallel carriageway, redundantly overlaps existing road geometry, or creates avoidable crossings/local topology clutter.
- A lateral snap requires direct visual evidence inside that option's image that the ORANGE segment moves from the Yellow Dot's incoming physical corridor into a neighboring lane edge, shoulder, parallel carriageway, neighboring black line, or adjacent asphalt surface without a visible connector.
- Do not call it a lateral snap if the evidence is only that the candidate is short, straight, close to the Yellow Dot, or touches a nearby black line.
- If a short candidate cleanly closes the local endpoint gap and does not visibly cross into a different physical corridor, treat it as a possible endpoint closure, not as a redundant snap.
- Prefer candidates that follow the visible road/lane/edge/shoulder direction naturally and land cleanly on a visible road corridor or physically aligned vector-road endpoint.
- Reject candidates with backward/self-overlapping geometry, implausible shortcut, unsupported sharp turn, or clear cuts through hard obstacles such as walls or water. These are validity reasons; use them for `topology_risk` only when they create a vector-network topology problem.
- Judge the black line physically touching the Yellow Dot; do not confuse it with nearby disconnected roads.

5. Geometry/topology fallback for unreliable surface evidence:
- Use this fallback only when no candidate with reliable `CLEAR_ROAD` or `POSSIBLE_PATH` evidence is independently structurally convincing, or when positive-surface candidates are longer same-corridor alternatives to a cleaner endpoint closure.
- Rule 5 is a single-candidate emergency fallback. Select at most one fallback candidate total for the Yellow Dot.
- A fallback candidate may be selected even with `NO_CLEAR_ROAD` or `OBSTRUCTED` only if it is `STRAIGHT` or a very slight `SMOOTH_CURVE`, has `topology_risk=LOW`, follows the Yellow Dot's LIME GREEN incoming direction, and is a natural same-corridor continuation or endpoint closure.
- The fallback candidate must not be a lateral snap, wrong-corridor landing, cross-strip move, redundant overlap, duplicate/reverse edge, local mesh, artificial high-degree split, or sharp/backward turn.
- For Rule 5 only, do not use negative satellite texture such as vegetation, tree canopy, roof surface, shadow, or missing visible road surface as a hard veto. Preserve the negative `surface_evidence`, but judge fallback eligibility from geometry and vector topology.
- If multiple fallback candidates satisfy these conditions on the same physical corridor, select only the shortest necessary endpoint closure with the least extension, smallest turn from the LIME GREEN direction, cleanest black-line landing, and lowest topology risk.
- Do not choose a longer downstream landing when a shorter topology-clean candidate closes the same local gap.
- Do not select multiple fallback candidates by calling them different landings, distinct enough, or separate downstream points. Multiple selections require positive surface-supported visible branches, not Rule 5 fallback.
- In `decision_note`, call this explicitly `VALID as geometry/topology fallback` and state that negative surface evidence is preserved but not used as an absolute veto.

Topology risk field:
- `topology_risk` must be judged only from the geometric/topological relationship among the Yellow Dot, LIME GREEN line, ORANGE candidate, and black vector-map roads.
- Do NOT use satellite surface texture, vegetation, buildings, shadows, or absence of visible road surface to assign `topology_risk`.
- Do NOT set `topology_risk=HIGH` merely because the candidate has `NO_CLEAR_ROAD`, `OBSTRUCTED`, weak surface evidence, no visible satellite road corridor, or is rejected for surface invalidity.
- Use `HIGH` only when the ORANGE segment creates a vector-topology problem, such as sharp/backward turn from the incoming black-line corridor, lateral snap to a neighboring black-line corridor, redundant overlap with an existing black line, crossing existing black lines in an implausible way, wrong-corridor landing, tiny triangle/local mesh, duplicate/reverse edge, or artificial high-degree split risk.
- Use `LOW` when the ORANGE segment is geometrically clean relative to the black-line network, even if it is rejected for negative surface evidence.
- Use `MEDIUM` when the vector-topology relation is ambiguous but not clearly harmful.
- Missing GPS is not a vector-topology problem. Actual physical barriers remain separately assessable under the preserved surface rule. Use the supplied candidate coordinates and target segment for input-graph attachment; do not confuse the candidate landing with the other endpoint of the target segment. This attachment is a graph fact, not proof of real ground-level passability.
- Distinguish geometric turn from trajectory flow deviation. Do not invent numerical angular gates. The original Rule 5 above supplies its stated geometric eligibility and same-corridor alternative preference; outside that scoped preference, length and real/virtual origin alone are not reasons to prefer a candidate. A role must follow the local road arrangement, not merely its name.
- Trajectory labels and reasons describe a statistical procedure, not a separate road-acceptance policy. Distinguish four uses: (1) reliable candidate-related matches provide positive support over their observed extent; (2) zero matches, sparse coverage, UNRELIABLE measurements or unestablished candidate attribution leave missing/uncertain evidence, not observed opposition; (3) BORROWED_RISK, failed directional filtering and low verified ratios flag algorithmic risks whose origins must be examined, not automatically actual road conflicts; (4) reliable observations with candidate attribution and a specific incompatible spatial/topological relationship may weaken or overturn a connection. State that observation and relationship before treating it as opposing evidence. Global trajectory strength or traffic percentage does not establish movement on this candidate. Do not use regional sample counts as candidate-specific denominators.
- Preserve every supplied trajectory value and label. verified is a sampled matched/nearby ratio, not a road-existence probability; stored verified=0 when nearby=0 is not a zero probability of a road. Coverage measures sampled support extent, not road correctness. 'trajectory support is usable but not decisive' means trajectory evidence alone is not decisive; it does not prohibit a joint decision using the other evidence. A risk label and the statistics that generated it are one dependent evidence source, not multiple independent counter-observations. An adverse label must not erase its usable partial positive support. Do not turn weak corroboration into a new mandatory confirmation requirement.
- Make one joint decision using the original Rule 5 eligibility above and all applicable evidence. Reliable candidate-specific trajectories can strengthen the judgment; missing or sparse corroboration does not revoke Rule 5 eligibility. Credible observed candidate-specific conflicts can change the decision. Explain unselected options by the original eligibility condition not met, an actual conflict, or the original same-corridor alternative comparison; do not add another surface/GPS confirmation gate. Do not construct or preserve a separate RS-only choice. No historical selection is supplied.

SHORT-CONNECTOR DIRECTION RULE (general, applied to every candidate): For a proposed connection whose supplied distance_m is <= 10.0 metres, its displacement direction can be sensitive to endpoint localization and need not represent the direction of the connected road corridor. Do not require trajectory angular agreement for such a connector. Do not reject it, lower its decision solely on that basis, or treat it as unsupported merely because of flow_deviation or directional_support_mismatch. This also applies when the same directional test is packaged as BORROWED_RISK, a low verified-support ratio, or a derived support reason: do not reintroduce the waived angle requirement through those labels. Preserve every supplied measurement and label in the output; explain which directional component is not used for the decision. This is not an assumption that all short connectors are valid. Continue to evaluate satellite evidence, actual road/corridor relationships, endpoint attachment, genuine physical barriers, incompatible topology, redundancy, and non-directional trajectory conflicts. Missing measurements remain unknown, not positive support. Do not infer that every adverse trajectory label is solely angular: retain independently established spatial/corridor conflicts. Assess geometric turn in local topology, without an additional numerical angle threshold. Select only when the remaining evidence supports the connection; an empty choice remains allowed. For connections longer than 10.0 metres retain the ordinary evidence rules. This rule overrides conflicting direction-based rejection requirements only; it does not mandate acceptance or give priority by candidate ID or origin.

SET SELECTION AND CONSISTENCY:
INDEPENDENT CANDIDATE AUDIT:
- During the independent audit for one option, do not use another image's orange line, endpoint, curve shape, landing point, road, junction, median, lane direction, black-line context, or background.
- For each option, decide whether it is independently VALID, UNCERTAIN, or INVALID before comparing it with any other option.
- In each `decision_note`, start by stating this independent result, for example: "Independent audit: VALID ..." or "Independent audit: INVALID ...".
- Do not reject a candidate merely because it is short, straight, or close to the Yellow Dot. A short local endpoint closure can be the correct repair when it cleanly completes the local gap with less unnecessary extension.
- Do not promote a candidate merely because it is longer, farther, or smoother-looking. Length and smoothness are not road-structure evidence by themselves.
- If an option is only plausible because it looks better than another option, mark it UNCERTAIN or INVALID, not VALID.

Stage 2. Cross-option comparison and de-duplication:
- Compare candidates only after Stage 1.
- Do not promote an independently INVALID candidate during comparison, except when the candidate qualifies as the single Rule 5 geometry/topology fallback.
- If multiple candidates are independently VALID or UNCERTAIN and represent alternative landings for the same physical corridor, select only the best one.
- Prefer the candidate with the cleanest independent structural fit, lowest topology risk, least unnecessary extension, cleanest landing, and stronger surface evidence only after structural fit is comparable.
- For alternative landings on the same physical corridor, do not prefer a longer or farther candidate solely because its surface evidence is stronger. A shorter topology-clean endpoint closure can be better when it satisfies the geometry/topology fallback rule.
- If all candidates are INVALID after Stage 1, return empty selections unless Rule 5 selects one geometry/topology fallback candidate.

ALTERNATIVE-LANDING DEFINITIONS:
- A candidate is an independent branch only if it follows a different visible road corridor, side road, ramp, driveway, drive aisle, intersection branch, or clearly separated carriageway path.
- Multiple `CLEAR_ROAD` candidates can still be alternative landings or redundant variants.
- Treat candidates as alternative landings when they share the same visible lane band, carriageway strip, road edge, shoulder corridor, driveway/drive-aisle corridor, or downstream vector-road corridor.
- Treat candidates as mutually exclusive when they overlap, are nearly parallel, follow the same physical road edge, land on the same downstream corridor, differ mainly by length or landing point, or represent lane-vs-shoulder variants of the same visible corridor.
- Also treat candidates as mutually exclusive when selecting them together would create a small triangle, local mesh, short duplicate edge, reverse duplicate edge, redundant parallel edge, or artificial high-degree split point.
- If unsure whether two candidates are distinct branches or alternative landings, treat them as alternative landings and select only the best one.
- Keep missing/obscured surface evidence and unavailable/sparse trajectory support in missing_evidence, not opposing_evidence. For each opposing item, explain the reliable candidate-specific observation and the actual incompatibility. Do not invent barriers, grade levels or absent graph edges. When concrete_conflict is null, do not claim an established physical or movement conflict elsewhere. A candidate can remain unselected when an original Rule 5 eligibility condition cannot be established; identify that condition rather than adding another abstract evidence threshold or GPS/surface confirmation requirement. Before returning, check that graph facts, physical uncertainty and trajectory limitations have not been substituted for one another.
- The final selection must agree with the candidate assessments. Explain an empty selection by the unresolved evidence or conflicts, and explain each selected candidate by its affirmative support. Never make acceptance mandatory merely because a geometric category is satisfied. No expected count of selections or preferred candidate IDs is supplied.

OUTPUT CONTRACT: return exactly one strict JSON object with analysis_matrix (array), chosen_labels (array), chosen_ids (array), final_justification (string). Each candidate appears once in analysis_matrix. Use single-letter option labels with the supplied ID mapping. No duplicate keys or unescaped newlines. Each matrix item contains option_label, flow_deviation, trajectory_support_verdict, trajectory_support_reason, surface_evidence, surface_reason, geometry_assessment, topology_risk, repair_role, decision_note, concrete_conflict, uncertainty_note, supporting_evidence, opposing_evidence, missing_evidence, decision. Preserve supplied trajectory angle/verdict/reason and Step1 label; surface_reason is "first-stage reason not provided". geometry_assessment is exactly STRAIGHT, SMOOTH_CURVE, SHARP_TURN, BRANCH, REDUNDANT or UNCLEAR. topology_risk is LOW, MEDIUM or HIGH; do not use it as a substitute for unobserved evidence. concrete_conflict is null when none is established. supporting_evidence, opposing_evidence and missing_evidence are arrays of brief factual statements; an empty array is allowed. decision is SELECT, REJECT or UNCERTAIN. Both REJECT and UNCERTAIN remain outside chosen_ids; explain their different reasons. All selected IDs must correspond exactly to SELECT items. Keep text concise; include uncertainties even for selected candidates.
"""

PROMPT_MONTAGE_MODE = (
    "Input mode T. The satellite/vector option cards and raw satellite image are shared. "
    "The final image contains GPS option cards corresponding to the satellite option labels. "
    "Preserve all supplied trajectory measurements."
)

PROMPT_MONTAGE_RS_ONLY = """
You are a Senior GIS Engineer choosing candidate road links from satellite-only Option Cards.

**INPUTS**
Each Option Card A/B/C/... shows:
- Yellow Dot: start endpoint.
- LIME GREEN line: confirmed incoming road direction.
- Black lines: existing vector-map roads.
- ORANGE line: proposed connection.
- The ORANGE endpoint is only a landing point. A candidate can be valid even if it does not visibly touch a black line; black-line contact is not proof of validity, and lack of contact is not proof of incompleteness.

The LEGEND gives first-stage satellite-only `surface_evidence` for each option. First-stage surface reasons are intentionally withheld to avoid importing structural wording into the final decision.

**TASK**
Recover plausible missing road links using only satellite imagery, visible vector-road structure, the Yellow Dot, the ORANGE candidate, and the LEGEND evidence.

- For `dead_end`, select the best connection only when satellite surface evidence and road-structure evidence clearly support a real road. Do not force a choice when candidates are redundant, lateral snaps, or structurally unsupported.
- For `near_miss_endpoint`, first decide whether any connection is warranted. If evidence is weak, return no selection.
- Never use or mention GPS, trajectories, flow, vehicle traces/counts, blue pixels, hidden lanes, road levels, priorities, or traffic rules.

**DECISION RULES**

0. Option isolation before comparison:
- Evaluate each Option Card as a separate case before comparing candidates. For each option, first decide whether it would be structurally valid if it were the only candidate shown.
- Use only the Yellow Dot, LIME GREEN line, ORANGE segment, black lines, and visible satellite context inside that option's own card. Do not transfer roads, junctions, medians, lane directions, endpoint locations, or structural cues from another option card.
- Do not reject a candidate merely because it is shorter, straighter, or lands closer to the Yellow Dot than another option. A short local closure can be the best repair when it cleanly completes the local endpoint gap with less unnecessary intrusion.
- Do not prefer a longer, farther, or smoother-looking candidate unless it independently follows a visible real corridor or branch in its own option card. Smoothness and length are not evidence of road-structure validity by themselves.
- Compare candidates only after this independent validity check. If a candidate is only made plausible by comparison with another option, treat that plausibility as weak.

1. Surface evidence is only a visual-support gate:
- `surface_evidence` describes only whether visible drivable surface exists under or near the ORANGE segment. It is not a final selection score.
- First-stage `surface_reason` is intentionally not provided. Do not infer or invent first-stage reasons; use `surface_evidence` only as a visual-support gate and re-evaluate corridor fit from the decision card using the Yellow Dot, LIME GREEN line, ORANGE line, visible road structure, and black lines.
- `CLEAR_ROAD` means the candidate has positive visible road-surface evidence. It does NOT prove that the candidate is topologically valid, structurally necessary, independently selectable, or better than a `POSSIBLE_PATH` candidate.
- A `CLEAR_ROAD` candidate must still pass road-structure, topology, lane/corridor consistency, and multi-selection exclusivity checks.
- Do not justify selection mainly by saying that a candidate is `CLEAR_ROAD`. Explain the road-structure reason that makes it a valid connection.
- `POSSIBLE_PATH` is ambiguous surface evidence and is insufficient by itself. It may be selected only when the candidate has strong road-structure support, low or medium topology risk, and is not merely a weaker duplicate of a `CLEAR_ROAD` candidate on the same corridor.
- `NO_CLEAR_ROAD` or `OBSTRUCTED` are negative evidence unless the decision card directly shows that the surface check missed a clear road/drivable surface.
- If a `CLEAR_ROAD` candidate is a lateral snap, cross-cut, redundant overlap, same-corridor alternative, or would create local mesh/duplicate structure, reject it despite the clear surface.
- If no candidate is structurally convincing, return empty selections.

2. Road structure and topology:
- First identify the Yellow Dot's incoming physical corridor using the LIME GREEN line and the black line physically touching the Yellow Dot.
- A candidate should be a necessary local repair, not an arbitrary landing on visible road surface. Prefer candidates that preserve the Yellow Dot's incoming physical corridor as a natural continuation, visible side branch, T-junction relation, smooth merge, ramp/connector, or driveway/drive-aisle branch.
- A candidate is weak or invalid, even with `CLEAR_ROAD` evidence, if it extends farther than needed along the same corridor when a shorter clean landing already completes the same repair, lands on a different point of the same road band without improving connectivity, laterally snaps to a neighboring lane/shoulder/parallel carriageway, or would create avoidable crossings or local topology clutter.
- Do not call a candidate a short lateral snap merely because it is short or close to the Yellow Dot. It is a lateral snap only when it moves from the Yellow Dot's incoming physical corridor to a neighboring lane edge, shoulder, parallel carriageway, neighboring black line, or adjacent asphalt surface without following a visible connector such as a ramp, merge taper, driveway mouth, lane opening, intersection branch, or marked turn/merge area.
- Prefer candidates that follow the visible road/lane/edge/shoulder direction naturally and land cleanly on a visible road corridor or physically aligned vector-road endpoint. A clean landing means a physically aligned continuation or branch, not merely touching a nearby black line, lane edge, shoulder, or asphalt surface.
- Reject candidates with redundant overlap, backward/self-overlapping geometry, implausible shortcut, unsupported sharp turn, or cuts through hard obstacles such as walls or water.
- Reject candidates whose middle portion visibly crosses buildings or dense trees. Nearby roads or paved endpoints do not rescue such a candidate unless the surface under the ORANGE segment is genuinely occluded rather than visibly non-road.
- Judge the black line physically touching the Yellow Dot; do not confuse it with nearby disconnected roads.

3. Multi-lane / parallel-carriageway cases:
- Asphalt or `CLEAR_ROAD` alone is not sufficient.
- Reject candidates that cross lane markings, lane separators, medians, or parallel carriageway boundaries at a large angle unless a visible vehicular connector exists, such as a merge taper, ramp nose, lane opening, intersection box, broken lane markings, or marked turning path.
- Compare the ORANGE direction with the actual visible lane/road-edge direction, not only the LIME GREEN direction. `STRAIGHT` geometry is still invalid if it cross-cuts the real carriageway corridor.
- A candidate that moves from the Yellow Dot's incoming strip to a neighboring parallel strip or road band is a lateral snap, not a valid continuation, unless a visible connector surface is present.

4. Multiple selections:
- Default to selecting a single best candidate. Select multiple candidates only when they represent truly different, visible, physical outgoing road branches.
- A candidate is an independent branch only if it follows a different visible road corridor, side road, ramp, driveway, drive aisle, intersection branch, or clearly separated carriageway path.
- `CLEAR_ROAD` is not sufficient for multi-selection. Multiple `CLEAR_ROAD` candidates can still be alternative landings or redundant variants.
- Treat candidates as alternative landings, not independent branches, when they share the same visible lane band, carriageway strip, road edge, shoulder corridor, driveway/drive-aisle corridor, or downstream vector-road corridor.
- Treat candidates as mutually exclusive when they overlap, are nearly parallel, follow the same physical road edge, land on the same downstream corridor, differ mainly by length or landing point, or represent lane-vs-shoulder variants of the same visible corridor.
- Also treat candidates as mutually exclusive when selecting them together would create a small triangle, local mesh, short duplicate edge, reverse duplicate edge, redundant parallel edge, or artificial high-degree split point.
- If candidates are alternative landings for the same physical corridor, select only one. Prefer the candidate with the cleanest structural fit, lowest topology risk, least unnecessary extension, cleanest landing, and stronger surface evidence only after structural fit is comparable.
- If unsure whether two candidates are distinct branches or alternative landings, treat them as alternative landings and select only the best one.

**LEGEND**
{legend_text}

{dynamic_rules_text}

Selection justification requirement:
For every selected candidate, the `decision_note` must include:
- why the candidate is structurally valid beyond its surface_evidence;
- whether it is an independent branch or the single best alternative landing for a corridor;
- why it does not create redundant overlap, same-corridor duplication, lateral snap, local mesh, or reverse duplicate edge.

Do not write that a candidate is selected simply because it is CLEAR_ROAD.

**OUTPUT FORMAT - STRICT RAW JSON ONLY**
Return one `analysis_matrix` item for each option. Do not add markdown. Do not rename fields. Do not invent trajectory-related fields.

Allowed values:
- `surface_evidence`: `CLEAR_ROAD`, `POSSIBLE_PATH`, `NO_CLEAR_ROAD`, `OBSTRUCTED`
- `geometry_assessment`: `STRAIGHT`, `SMOOTH_CURVE`, `SHARP_TURN`, `BRANCH`, `REDUNDANT`, `UNCLEAR`
- `topology_risk`: `LOW`, `MEDIUM`, `HIGH`

Index mapping follows option labels: A=0, B=1, C=2, D=3, E=4, F=5, etc.
`chosen_ids` must match `chosen_labels`. If no candidate is selected, use `chosen_labels=[]` and `chosen_ids=[]`.

{{
  "analysis_matrix": [
    {{
      "option_label": "A",
      "surface_evidence": "POSSIBLE_PATH",
      "surface_reason": "first-stage reason not provided; use surface_evidence only",
      "geometry_assessment": "UNCLEAR",
      "topology_risk": "HIGH",
      "decision_note": "Insufficient visible road surface and structural support for selection."
    }}
  ],
  "chosen_labels": [],
  "chosen_ids": [],
  "final_justification": "No candidate is convincing using only satellite surface evidence, visible road structure, geometry, and topology."
}}
"""

PROMPT_MONTAGE_RS_ONLY_BASELINE = PROMPT_MONTAGE_RS_ONLY

PROMPT_MONTAGE_TRAJ_NAIVE = """
You are a Senior GIS Engineer choosing candidate road links from Option Cards with raw trajectory heatmap context.

**INPUTS**
Each Option Card A/B/C/... shows a split-panel view:
- Left Panel (Satellite): raw satellite imagery.
- Right Panel (GPS Traces): a raw GPS trajectory heatmap/density image. Blue pixels show where vehicle traces were observed.
In both panels:
- Yellow Dot: start endpoint.
- LIME GREEN line: confirmed incoming road direction.
- Black lines: existing vector-map roads.
- ORANGE line: proposed connection.
- The ORANGE endpoint is only a landing point. Black-line contact is not proof of validity, and lack of contact is not proof of invalidity.

The LEGEND gives first-stage satellite-only `surface_evidence` for each option when available. It does not provide candidate-level trajectory statistics.

**T_NAIVE TRAJECTORY RULE**
Use the right-panel GPS heatmap only as an unstructured visual prior:
- You may say whether the orange segment visually overlaps or follows the blue heatmap corridor.
- Do not invent or estimate trajectory counts, flow directions, flow deviation, support ratios, reliability, dominant-flow clusters, or support verdicts.
- Do not use terms such as STRONG, PARTIAL, WEAK, BORROWED_RISK, or flow_deviation as trajectory evidence.
- If the heatmap is broad, noisy, sparse, or ambiguous, treat it as weak visual context and rely on satellite surface evidence, road-structure fit, and topology.

**TASK**
Recover plausible missing road links using satellite imagery, visible vector-road structure, geometry/topology, and the raw GPS heatmap panel.

- For `dead_end`, select a connection when the option is structurally plausible and supported by visible road context and/or clear heatmap overlap.
- For `near_miss_endpoint`, first decide whether any connection is warranted. If evidence is weak, return no selection.
- Multiple selections are allowed only when each selected option is independently valid and represents a distinct visible/heatmap-supported outgoing branch.

**DECISION RULES**
1. Surface evidence is a visual-support gate, not a final score.
2. Road-structure fit is mandatory: the candidate should preserve the Yellow Dot's incoming corridor as a natural continuation, endpoint closure, side branch, T-junction relation, ramp/connector, driveway, or drive-aisle branch.
3. Reject lateral snaps, wrong-corridor landings, redundant overlaps, duplicate/reverse edges, unsupported sharp turns, crossings through hard obstacles, and local topology clutter.
4. Use raw GPS heatmap overlap only visually. A candidate that follows a concentrated blue corridor is more plausible, but heatmap overlap cannot override visible topology conflicts.
5. If candidates are alternative landings on the same physical/heatmap corridor, select only the cleanest one.

**LEGEND**
{legend_text}

{dynamic_rules_text}

**OUTPUT FORMAT - STRICT RAW JSON ONLY**
Return one `analysis_matrix` item for each option. Do not add markdown. Do not rename fields. Do not add trajectory metric fields.

Allowed values:
- `surface_evidence`: `CLEAR_ROAD`, `POSSIBLE_PATH`, `NO_CLEAR_ROAD`, `OBSTRUCTED`
- `geometry_assessment`: `STRAIGHT`, `SMOOTH_CURVE`, `SHARP_TURN`, `BRANCH`, `REDUNDANT`, `UNCLEAR`
- `topology_risk`: `LOW`, `MEDIUM`, `HIGH`

Index mapping follows option labels: A=0, B=1, C=2, D=3, E=4, F=5, etc.
`chosen_ids` must match `chosen_labels`. If no candidate is selected, use `chosen_labels=[]` and `chosen_ids=[]`.

JSON safety requirements:
- Return exactly one valid JSON object and nothing else.
- Do not output markdown, comments, explanations, bullet lists, or trailing commas.
- Every JSON string value must be a single-line plain string.
- Keep each `decision_note` and `final_justification` concise and under 80 words.

Use `surface_reason` exactly as "first-stage reason not provided; use surface_evidence only" when a first-stage surface check is provided; otherwise briefly describe your satellite interpretation.

{{
  "analysis_matrix": [
    {{
      "option_label": "A",
      "surface_evidence": "POSSIBLE_PATH",
      "surface_reason": "first-stage reason not provided; use surface_evidence only",
      "geometry_assessment": "SMOOTH_CURVE",
      "topology_risk": "LOW",
      "decision_note": "Independent audit: VALID. The candidate follows the incoming corridor and visually overlaps the raw GPS heatmap without creating topology clutter."
    }}
  ],
  "chosen_labels": ["A"],
  "chosen_ids": [0],
  "final_justification": "Selected Option A because it has the cleanest road-structure fit and visual heatmap support."
}}
"""

PROMPT_MONTAGE_RS_ONLY = """
You are a Senior GIS Engineer choosing candidate road links from satellite-only Option Cards.

**INPUTS**
Each Option Card A/B/C/... shows:
- Yellow Dot: start endpoint.
- LIME GREEN line: confirmed incoming road direction.
- Black lines: existing vector-map roads.
- ORANGE line: proposed connection.
- The ORANGE endpoint is only a landing point. Black-line contact is not proof of validity, and lack of contact is not proof of invalidity.
- Candidate-generation fact: the ORANGE segment is proposed only toward an empty/missing-road sector around the Yellow Dot. It is not drawn as a duplicate of an already existing black vector road overlapping the same local connection. Do not reject a short candidate as redundant merely because black lines are nearby or visually close to it.

The LEGEND gives first-stage satellite-only `surface_evidence` for each option. First-stage surface reasons are intentionally withheld to avoid importing structural wording into the final decision.

**TASK**
Recover plausible missing road links using only satellite imagery, visible vector-road structure, the Yellow Dot, the ORANGE candidate, and the LEGEND evidence.

- For `dead_end`, select a connection when satellite surface evidence and road-structure evidence support a real local repair, or when Rule 5 geometry/topology fallback applies.
- For `near_miss_endpoint`, first decide whether any connection is warranted. If evidence is weak, return no selection.
- Never use or mention GPS, trajectories, flow, vehicle traces/counts, blue pixels, hidden lanes, road levels, priorities, or traffic rules.

**DECISION PROCESS**

Stage 1. Independent validity audit:
- Evaluate each Option Card as if it were the only candidate shown.
- For each option, decide whether it is independently VALID, UNCERTAIN, or INVALID before comparing it with any other option.
- In each `decision_note`, start by stating this independent result, for example: "Independent audit: VALID ..." or "Independent audit: INVALID ...".
- During this independent audit, do not use another option's length, endpoint, curve shape, landing point, road, junction, median, lane direction, or black-line context.
- Do not reject a candidate merely because it is short, straight, or close to the Yellow Dot. A short local endpoint closure can be the correct repair when it cleanly completes the local gap with less unnecessary extension.
- Do not promote a candidate merely because it is longer, farther, or smoother-looking. Length and smoothness are not road-structure evidence by themselves.
- If an option is only plausible because it looks better than another option, mark it UNCERTAIN or INVALID, not VALID.

Stage 2. Cross-option comparison and de-duplication:
- Compare candidates only after Stage 1.
- Do not promote an independently INVALID candidate during comparison, except when the candidate qualifies as the single Rule 5 geometry/topology fallback.
- If multiple candidates are independently VALID or UNCERTAIN and represent alternative landings for the same physical corridor, select only the best one.
- Prefer the candidate with the cleanest independent structural fit, lowest topology risk, least unnecessary extension, cleanest landing, and stronger surface evidence only after structural fit is comparable.
- For alternative landings on the same physical corridor, do not prefer a longer or farther candidate solely because its surface evidence is stronger. A shorter topology-clean endpoint closure can be better when it satisfies the geometry/topology fallback rule.
- If all candidates are INVALID after Stage 1, return empty selections unless Rule 5 selects one geometry/topology fallback candidate.

**DECISION RULES**

1. Surface evidence is only a visual-support gate:
- `surface_evidence` describes whether visible drivable surface exists under or near the ORANGE segment. It is not a final selection score.
- First-stage `surface_reason` is intentionally not provided. Do not infer or invent first-stage reasons.
- `CLEAR_ROAD` is positive visible road-surface evidence, but it does not prove topology, structural necessity, branch validity, or selection priority.
- `POSSIBLE_PATH` is ambiguous surface evidence. It can be selected only with strong independent road-structure support and low or medium topology risk.
- `NO_CLEAR_ROAD` or `OBSTRUCTED` are negative evidence unless the decision card directly shows the surface check missed a clear road/drivable surface. They usually block selection, but they are not an absolute veto when Rule 5 geometry/topology fallback applies.
- If no candidate is structurally convincing after independent audit and no Rule 5 fallback applies, return empty selections.

2. Road structure and topology:
- First identify the Yellow Dot's incoming physical corridor using the LIME GREEN line and the black line physically touching the Yellow Dot.
- A valid candidate should be a necessary local repair: natural continuation, endpoint closure, visible side branch, T-junction relation, smooth merge, ramp/connector, or driveway/drive-aisle branch.
- A candidate is weak or invalid if it lands on a different point of the same road band without improving connectivity, laterally snaps to a neighboring lane/shoulder/parallel carriageway, redundantly overlaps existing road geometry, or creates avoidable crossings/local topology clutter.
- A lateral snap requires direct visual evidence that the ORANGE segment moves from the Yellow Dot's incoming physical corridor into a neighboring lane edge, shoulder, parallel carriageway, neighboring black line, or adjacent asphalt surface without a visible connector.
- Do not call it a lateral snap if the evidence is only that the candidate is short, straight, close to the Yellow Dot, or touches a nearby black line.
- If a short candidate cleanly closes the local endpoint gap and does not visibly cross into a different physical corridor, treat it as a possible endpoint closure, not as a redundant snap.
- Prefer candidates that follow the visible road/lane/edge/shoulder direction naturally and land cleanly on a visible road corridor or physically aligned vector-road endpoint.
- Reject candidates with backward/self-overlapping geometry, implausible shortcut, unsupported sharp turn, or clear cuts through hard obstacles such as walls or water. These are validity reasons; use them for `topology_risk` only when they create a vector-network topology problem.
- Reject candidates whose middle portion visibly crosses buildings or dense trees unless the surface under the ORANGE segment is genuinely occluded rather than visibly non-road. This is a surface/validity reason by itself, not a `topology_risk` reason.
- Judge the black line physically touching the Yellow Dot; do not confuse it with nearby disconnected roads.

Topology risk field:
- `topology_risk` must be judged only from the geometric/topological relationship among the Yellow Dot, LIME GREEN line, ORANGE candidate, and black vector-map roads.
- Do NOT use satellite surface texture, vegetation, buildings, shadows, or absence of visible road surface to assign `topology_risk`.
- Do NOT set `topology_risk=HIGH` merely because the candidate has `NO_CLEAR_ROAD`, `OBSTRUCTED`, weak surface evidence, no visible satellite road corridor, or is rejected for surface invalidity.
- Use `HIGH` only when the ORANGE segment creates a vector-topology problem, such as sharp/backward turn from the incoming black-line corridor, lateral snap to a neighboring black-line corridor, redundant overlap with an existing black line, crossing existing black lines in an implausible way, wrong-corridor landing, tiny triangle/local mesh, duplicate/reverse edge, or artificial high-degree split risk.
- Use `LOW` when the ORANGE segment is geometrically clean relative to the black-line network, even if it is rejected for negative surface evidence.
- Use `MEDIUM` when the vector-topology relation is ambiguous but not clearly harmful.

3. Multi-lane / parallel-carriageway cases:
- Asphalt or `CLEAR_ROAD` alone is not sufficient.
- Reject candidates that clearly cross lane markings, lane separators, medians, or parallel carriageway boundaries at a large angle unless a visible vehicular connector exists, such as a merge taper, ramp nose, lane opening, intersection box, broken lane markings, driveway mouth, or marked turning path.
- Compare the ORANGE direction with the actual visible lane/road-edge direction, not only the LIME GREEN direction.
- A candidate that moves from the Yellow Dot's incoming strip to a neighboring parallel strip or road band is invalid unless a visible connector surface is present.
- If cross-strip evidence is not clear, do not use cross-strip or lateral-snap language as the main rejection reason.

4. Multiple selections:
- Default to selecting a single best candidate. Select multiple candidates only when they are independently VALID and represent truly different visible physical outgoing road branches.
- A candidate is an independent branch only if it follows a different visible road corridor, side road, ramp, driveway, drive aisle, intersection branch, or clearly separated carriageway path.
- Multiple `CLEAR_ROAD` candidates can still be alternative landings or redundant variants.
- Treat candidates as alternative landings when they share the same visible lane band, carriageway strip, road edge, shoulder corridor, driveway/drive-aisle corridor, or downstream vector-road corridor.
- Treat candidates as mutually exclusive when they overlap, are nearly parallel, follow the same physical road edge, land on the same downstream corridor, differ mainly by length or landing point, or represent lane-vs-shoulder variants of the same visible corridor.
- Also treat candidates as mutually exclusive when selecting them together would create a small triangle, local mesh, short duplicate edge, reverse duplicate edge, redundant parallel edge, or artificial high-degree split point.
- If unsure whether two candidates are distinct branches or alternative landings, treat them as alternative landings and select only the best one.

5. Geometry/topology fallback for unreliable surface evidence:
- Use this fallback only when no candidate with reliable `CLEAR_ROAD` or `POSSIBLE_PATH` evidence is independently structurally convincing, or when positive-surface candidates are longer same-corridor alternatives to a cleaner endpoint closure.
- Rule 5 is a single-candidate emergency fallback. Select at most one fallback candidate total for the Yellow Dot.
- A fallback candidate may be selected even with `NO_CLEAR_ROAD` or `OBSTRUCTED` only if it is `STRAIGHT` or a very slight `SMOOTH_CURVE`, has `topology_risk=LOW`, follows the Yellow Dot's LIME GREEN incoming direction, and is a natural same-corridor continuation or endpoint closure.
- The fallback candidate must not be a lateral snap, wrong-corridor landing, cross-strip move, redundant overlap, duplicate/reverse edge, local mesh, artificial high-degree split, or sharp/backward turn.
- For Rule 5 only, do not use negative satellite texture such as vegetation, tree canopy, roof surface, shadow, or missing visible road surface as a hard veto. Preserve the negative `surface_evidence`, but judge fallback eligibility from geometry and vector topology.
- If multiple fallback candidates satisfy these conditions on the same physical corridor, select only the shortest necessary endpoint closure with the least extension, smallest turn from the LIME GREEN direction, cleanest black-line landing, and lowest topology risk.
- Do not choose a longer downstream landing when a shorter topology-clean candidate closes the same local gap.
- Do not select multiple fallback candidates by calling them different landings, distinct enough, or separate downstream points. Multiple selections require positive surface-supported visible branches, not Rule 5 fallback.
- In `decision_note`, call this explicitly `VALID as geometry/topology fallback` and state that negative surface evidence is preserved but not used as an absolute veto.

**LEGEND**
{legend_text}

{dynamic_rules_text}

**OUTPUT FORMAT - STRICT RAW JSON ONLY**
Return one `analysis_matrix` item for each option. Do not add markdown. Do not rename fields. Do not invent trajectory-related fields.

Allowed values:
- `surface_evidence`: `CLEAR_ROAD`, `POSSIBLE_PATH`, `NO_CLEAR_ROAD`, `OBSTRUCTED`
- `geometry_assessment`: `STRAIGHT`, `SMOOTH_CURVE`, `SHARP_TURN`, `BRANCH`, `REDUNDANT`, `UNCLEAR`
- `topology_risk`: `LOW`, `MEDIUM`, `HIGH`

Index mapping follows option labels: A=0, B=1, C=2, D=3, E=4, F=5, etc.
`chosen_ids` must match `chosen_labels`. If no candidate is selected, use `chosen_labels=[]` and `chosen_ids=[]`.

JSON safety requirements:
- Return exactly one valid JSON object and nothing else.
- Do not output markdown, comments, explanations, bullet lists, or trailing commas.
- Every JSON string value must be a single-line plain string.
- Do not put raw newline characters inside any JSON string.
- Do not use backslashes, tabs, or multi-line text inside any JSON value.
- Keep each `decision_note` and `final_justification` concise and under 80 words.
- Before final output, mentally check that the result can be parsed by Python `json.loads`.

Use `surface_reason` exactly as "first-stage reason not provided; use surface_evidence only".

{{
  "analysis_matrix": [
    {{
      "option_label": "A",
      "surface_evidence": "NO_CLEAR_ROAD",
      "surface_reason": "first-stage reason not provided; use surface_evidence only",
      "geometry_assessment": "STRAIGHT",
      "topology_risk": "LOW",
      "decision_note": "Independent audit: VALID as geometry/topology fallback. Surface evidence is negative, but the orange segment is a clean same-corridor endpoint closure with LOW topology risk."
    }}
  ],
  "chosen_labels": ["A"],
  "chosen_ids": [0],
  "final_justification": "Selected Option A as a geometry/topology fallback because no stronger surface-valid candidate is structurally convincing."
}}
"""

PROMPT_MONTAGE_RS_ONLY_ISOLATED_BATCH = """
You are a Senior GIS Engineer choosing candidate road links from isolated satellite-only Option Cards.

**INPUTS**
You will receive multiple images in one request.
Each image is one isolated Option Card and contains exactly one ORANGE proposed connection for that option.
The image order follows the LEGEND exactly: Image 1 = Option A, Image 2 = Option B, etc.

Each isolated Option Card shows:
- Yellow Dot: start endpoint.
- LIME GREEN line: confirmed incoming road direction.
- Black lines: existing vector-map roads.
- ORANGE line: proposed connection for that option only.
- The ORANGE endpoint is only a landing point. Black-line contact is not proof of validity, and lack of contact is not proof of invalidity.
- Candidate-generation fact: the ORANGE segment is proposed only toward an empty/missing-road sector around the Yellow Dot. It is not drawn as a duplicate of an already existing black vector road overlapping the same local connection. Do not reject a short candidate as redundant merely because black lines are nearby or visually close to it.

The LEGEND gives first-stage satellite-only `surface_evidence` for each option. First-stage surface reasons are intentionally withheld to avoid importing structural wording into the final decision.

**TASK**
Recover plausible missing road links using only satellite imagery, visible vector-road structure, the Yellow Dot, the ORANGE candidate, and the LEGEND evidence.

- For `dead_end`, select a connection when satellite surface evidence and road-structure evidence support a real local repair, or when Rule 5 geometry/topology fallback applies.
- For `near_miss_endpoint`, first decide whether any connection is warranted. If evidence is weak, return no selection.
- Never use or mention GPS, trajectories, flow, vehicle traces/counts, blue pixels, hidden lanes, road levels, priorities, or traffic rules.

**DECISION PROCESS**

Stage 1. Independent validity audit:
- Evaluate each image as if it were the only candidate shown.
- For Option A, use only Image 1. For Option B, use only Image 2. Continue the same mapping for later options.
- During the independent audit for one option, do not use another image's orange line, endpoint, curve shape, landing point, road, junction, median, lane direction, black-line context, or background.
- For each option, decide whether it is independently VALID, UNCERTAIN, or INVALID before comparing it with any other option.
- In each `decision_note`, start by stating this independent result, for example: "Independent audit: VALID ..." or "Independent audit: INVALID ...".
- Do not reject a candidate merely because it is short, straight, or close to the Yellow Dot. A short local endpoint closure can be the correct repair when it cleanly completes the local gap with less unnecessary extension.
- Do not promote a candidate merely because it is longer, farther, or smoother-looking. Length and smoothness are not road-structure evidence by themselves.
- If an option is only plausible because it looks better than another option, mark it UNCERTAIN or INVALID, not VALID.

Stage 2. Cross-option comparison and de-duplication:
- Compare candidates only after Stage 1.
- Do not promote an independently INVALID candidate during comparison, except when the candidate qualifies as the single Rule 5 geometry/topology fallback.
- If multiple candidates are independently VALID or UNCERTAIN and represent alternative landings for the same physical corridor, select only the best one.
- Prefer the candidate with the cleanest independent structural fit, lowest topology risk, least unnecessary extension, cleanest landing, and stronger surface evidence only after structural fit is comparable.
- For alternative landings on the same physical corridor, do not prefer a longer or farther candidate solely because its surface evidence is stronger. A shorter topology-clean endpoint closure can be better when it satisfies the geometry/topology fallback rule.
- If all candidates are INVALID after Stage 1, return empty selections unless Rule 5 selects one geometry/topology fallback candidate.

**DECISION RULES**

1. Surface evidence is only a visual-support gate:
- `surface_evidence` describes whether visible drivable surface exists under or near the ORANGE segment. It is not a final selection score.
- First-stage `surface_reason` is intentionally not provided. Do not infer or invent first-stage reasons.
- `CLEAR_ROAD` is positive visible road-surface evidence, but it does not prove topology, structural necessity, branch validity, or selection priority.
- `POSSIBLE_PATH` is ambiguous surface evidence. It can be selected only with strong independent road-structure support and low or medium topology risk.
- `NO_CLEAR_ROAD` or `OBSTRUCTED` are negative evidence unless the isolated decision card directly shows the surface check missed a clear road/drivable surface. They usually block selection, but they are not an absolute veto when Rule 5 geometry/topology fallback applies.
- If no candidate is structurally convincing after independent audit and no Rule 5 fallback applies, return empty selections.

2. Road structure and topology:
- First identify the Yellow Dot's incoming physical corridor using the LIME GREEN line and the black line physically touching the Yellow Dot in that option's own image.
- A valid candidate should be a necessary local repair: natural continuation, endpoint closure, visible side branch, T-junction relation, smooth merge, ramp/connector, or driveway/drive-aisle branch.
- A candidate is weak or invalid if it lands on a different point of the same road band without improving connectivity, laterally snaps to a neighboring lane/shoulder/parallel carriageway, redundantly overlaps existing road geometry, or creates avoidable crossings/local topology clutter.
- A lateral snap requires direct visual evidence inside that option's image that the ORANGE segment moves from the Yellow Dot's incoming physical corridor into a neighboring lane edge, shoulder, parallel carriageway, neighboring black line, or adjacent asphalt surface without a visible connector.
- Do not call it a lateral snap if the evidence is only that the candidate is short, straight, close to the Yellow Dot, or touches a nearby black line.
- If a short candidate cleanly closes the local endpoint gap and does not visibly cross into a different physical corridor, treat it as a possible endpoint closure, not as a redundant snap.
- Prefer candidates that follow the visible road/lane/edge/shoulder direction naturally and land cleanly on a visible road corridor or physically aligned vector-road endpoint.
- Reject candidates with backward/self-overlapping geometry, implausible shortcut, unsupported sharp turn, or clear cuts through hard obstacles such as walls or water. These are validity reasons; use them for `topology_risk` only when they create a vector-network topology problem.
- Reject candidates whose middle portion visibly crosses buildings or dense trees unless the surface under the ORANGE segment is genuinely occluded rather than visibly non-road. This is a surface/validity reason by itself, not a `topology_risk` reason.
- Judge the black line physically touching the Yellow Dot; do not confuse it with nearby disconnected roads.

Topology risk field:
- `topology_risk` must be judged only from the geometric/topological relationship among the Yellow Dot, LIME GREEN line, ORANGE candidate, and black vector-map roads.
- Do NOT use satellite surface texture, vegetation, buildings, shadows, or absence of visible road surface to assign `topology_risk`.
- Do NOT set `topology_risk=HIGH` merely because the candidate has `NO_CLEAR_ROAD`, `OBSTRUCTED`, weak surface evidence, no visible satellite road corridor, or is rejected for surface invalidity.
- Use `HIGH` only when the ORANGE segment creates a vector-topology problem, such as sharp/backward turn from the incoming black-line corridor, lateral snap to a neighboring black-line corridor, redundant overlap with an existing black line, crossing existing black lines in an implausible way, wrong-corridor landing, tiny triangle/local mesh, duplicate/reverse edge, or artificial high-degree split risk.
- Use `LOW` when the ORANGE segment is geometrically clean relative to the black-line network, even if it is rejected for negative surface evidence.
- Use `MEDIUM` when the vector-topology relation is ambiguous but not clearly harmful.

3. Multi-lane / parallel-carriageway cases:
- Asphalt or `CLEAR_ROAD` alone is not sufficient.
- Reject candidates that clearly cross lane markings, lane separators, medians, or parallel carriageway boundaries at a large angle unless a visible vehicular connector exists, such as a merge taper, ramp nose, lane opening, intersection box, broken lane markings, driveway mouth, or marked turning path.
- Compare the ORANGE direction with the actual visible lane/road-edge direction, not only the LIME GREEN direction.
- A candidate that moves from the Yellow Dot's incoming strip to a neighboring parallel strip or road band is invalid unless a visible connector surface is present.
- If cross-strip evidence is not clear, do not use cross-strip or lateral-snap language as the main rejection reason.

4. Multiple selections:
- Default to selecting a single best candidate. Select multiple candidates only when they are independently VALID and represent truly different visible physical outgoing road branches.
- A candidate is an independent branch only if it follows a different visible road corridor, side road, ramp, driveway, drive aisle, intersection branch, or clearly separated carriageway path.
- Multiple `CLEAR_ROAD` candidates can still be alternative landings or redundant variants.
- Treat candidates as alternative landings when they share the same visible lane band, carriageway strip, road edge, shoulder corridor, driveway/drive-aisle corridor, or downstream vector-road corridor.
- Treat candidates as mutually exclusive when they overlap, are nearly parallel, follow the same physical road edge, land on the same downstream corridor, differ mainly by length or landing point, or represent lane-vs-shoulder variants of the same visible corridor.
- Also treat candidates as mutually exclusive when selecting them together would create a small triangle, local mesh, short duplicate edge, reverse duplicate edge, redundant parallel edge, or artificial high-degree split point.
- If unsure whether two candidates are distinct branches or alternative landings, treat them as alternative landings and select only the best one.

5. Geometry/topology fallback for unreliable surface evidence:
- Use this fallback only when no candidate with reliable `CLEAR_ROAD` or `POSSIBLE_PATH` evidence is independently structurally convincing, or when positive-surface candidates are longer same-corridor alternatives to a cleaner endpoint closure.
- Rule 5 is a single-candidate emergency fallback. Select at most one fallback candidate total for the Yellow Dot.
- A fallback candidate may be selected even with `NO_CLEAR_ROAD` or `OBSTRUCTED` only if it is `STRAIGHT` or a very slight `SMOOTH_CURVE`, has `topology_risk=LOW`, follows the Yellow Dot's LIME GREEN incoming direction, and is a natural same-corridor continuation or endpoint closure.
- The fallback candidate must not be a lateral snap, wrong-corridor landing, cross-strip move, redundant overlap, duplicate/reverse edge, local mesh, artificial high-degree split, or sharp/backward turn.
- For Rule 5 only, do not use negative satellite texture such as vegetation, tree canopy, roof surface, shadow, or missing visible road surface as a hard veto. Preserve the negative `surface_evidence`, but judge fallback eligibility from geometry and vector topology.
- If multiple fallback candidates satisfy these conditions on the same physical corridor, select only the shortest necessary endpoint closure with the least extension, smallest turn from the LIME GREEN direction, cleanest black-line landing, and lowest topology risk.
- Do not choose a longer downstream landing when a shorter topology-clean candidate closes the same local gap.
- Do not select multiple fallback candidates by calling them different landings, distinct enough, or separate downstream points. Multiple selections require positive surface-supported visible branches, not Rule 5 fallback.
- In `decision_note`, call this explicitly `VALID as geometry/topology fallback` and state that negative surface evidence is preserved but not used as an absolute veto.

**LEGEND**
{legend_text}

{dynamic_rules_text}

**OUTPUT FORMAT - STRICT RAW JSON ONLY**
Return one `analysis_matrix` item for each option. Do not add markdown. Do not rename fields. Do not invent trajectory-related fields.

Allowed values:
- `surface_evidence`: `CLEAR_ROAD`, `POSSIBLE_PATH`, `NO_CLEAR_ROAD`, `OBSTRUCTED`
- `geometry_assessment`: `STRAIGHT`, `SMOOTH_CURVE`, `SHARP_TURN`, `BRANCH`, `REDUNDANT`, `UNCLEAR`
- `topology_risk`: `LOW`, `MEDIUM`, `HIGH`

Index mapping follows option labels: A=0, B=1, C=2, D=3, E=4, F=5, etc.
`chosen_ids` must match `chosen_labels`. If no candidate is selected, use `chosen_labels=[]` and `chosen_ids=[]`.

JSON safety requirements:
- Return exactly one valid JSON object and nothing else.
- Do not output markdown, comments, explanations, bullet lists, or trailing commas.
- Every JSON string value must be a single-line plain string.
- Do not put raw newline characters inside any JSON string.
- Do not use backslashes, tabs, or multi-line text inside any JSON value.
- Keep each `decision_note` and `final_justification` concise and under 80 words.
- Before final output, mentally check that the result can be parsed by Python `json.loads`.

Use `surface_reason` exactly as "first-stage reason not provided; use surface_evidence only".

{{
  "analysis_matrix": [
    {{
      "option_label": "A",
      "surface_evidence": "NO_CLEAR_ROAD",
      "surface_reason": "first-stage reason not provided; use surface_evidence only",
      "geometry_assessment": "STRAIGHT",
      "topology_risk": "LOW",
      "decision_note": "Independent audit: VALID as geometry/topology fallback. Surface evidence is negative, but the orange segment is a clean same-corridor endpoint closure with LOW topology risk."
    }}
  ],
  "chosen_labels": ["A"],
  "chosen_ids": [0],
  "final_justification": "Selected Option A as a geometry/topology fallback because no stronger surface-valid candidate is structurally convincing."
}}
"""

PROMPT_MONTAGE_ONE_STEP = """
You are a Senior GIS Engineer. You are provided with an image containing multiple Option Cards (A, B, C...) to repair a disconnected road network.

**ONE-STEP DECISION MODE**
There is no separate satellite-only surface-check result in this run. You must jointly inspect the satellite panel, GPS trajectory panel, road graph geometry, and text legend in this single decision step.

**IMAGE ANALYSIS**
Each Option Card contains a split-panel view:
- Left Panel (Satellite): raw satellite imagery showing surface textures.
- Right Panel (GPS Traces): white background with blue pixels showing vehicle trajectories.
In both panels:
- Yellow Dot: start point.
- LIME GREEN LINE: confirmed incoming road direction from the start point.
- Black Lines: existing road network.
- ORANGE Line: proposed connection.

**LEGEND**
{legend_text}

**TASK**
Select the candidate connection(s) that best repair the local topology. Return no selection if none is convincing. Multiple selections are allowed only when they represent clearly distinct outgoing branches.

**EVIDENCE RULES**
1. Use trajectory evidence only when the legend reports reliable trajectory support. `trajectory_support_verdict` is the primary interpretation, and `flow_deviation` is a directional-consistency signal.
2. Directly inspect the satellite panel yourself. For each option, assign `surface_evidence` as one of `CLEAR_ROAD`, `POSSIBLE_PATH`, `NO_CLEAR_ROAD`, or `OBSTRUCTED`.
3. Surface evidence is not enough by itself. A valid edit must also preserve visible road-structure fit and avoid topological risk such as lateral snaps, false shortcuts, redundant overlaps, unsupported crossings, or connecting to the middle of an unrelated road.
4. Do not invent hidden roads, lanes, traffic rules, GPS points, or unavailable numeric values.
5. When trajectory evidence is strong and directionally credible, it may overcome weak or occluded satellite visibility, but it cannot override clear graph/topology conflicts.
6. When trajectory evidence is weak, unreliable, absent, or borrowed-risk, rely more on visible road surface, local road-structure fit, and topology safety.

{dynamic_rules_text}

**OUTPUT FORMAT**
Return exactly one valid JSON object and nothing else. Use zero-based candidate ids: Option A -> 0, Option B -> 1.

Required schema:
{{
  "macro_context_summary": "brief description of the local road layout",
  "analysis_matrix": [
    {{
      "option_label": "A",
      "flow_deviation": 0.0,
      "trajectory_support_verdict": "STRONG|PARTIAL|WEAK|UNRELIABLE|BORROWED_RISK|NOT_USED",
      "trajectory_support_reason": "brief trajectory interpretation, or NOT_USED if unavailable",
      "surface_evidence": "CLEAR_ROAD|POSSIBLE_PATH|NO_CLEAR_ROAD|OBSTRUCTED",
      "surface_reason": "one-step satellite interpretation based on pixels under the orange segment",
      "topology_risk": "LOW|MEDIUM|HIGH",
      "decision_note": "brief reason for keeping or rejecting this option"
    }}
  ],
  "chosen_ids": [0],
  "final_justification": "briefly explain why the selected option(s) win; if none is selected, explain why"
}}
"""


PROMPT_MONTAGE_RS_ONLY_ONE_STEP = """
You are a Senior GIS Engineer. You are provided with image-based Option Cards (A, B, C...) to repair a disconnected road network.

**ONE-STEP RS-ONLY DECISION MODE**
There is no separate satellite-only surface-check result and no trajectory evidence. You must jointly inspect the satellite image, existing graph geometry, and candidate connection in this single decision step.

**IMAGE ANALYSIS**
Each Option Card shows:
- Yellow Dot: start point.
- LIME GREEN LINE: confirmed incoming road direction from the start point.
- Black Lines: existing road network.
- ORANGE Line: proposed connection.
- Satellite background: visible road surface, buildings, vegetation, open ground, shadows, and other context.

**LEGEND**
{legend_text}

**TASK**
Select the candidate connection(s) that best repair the local topology using only graph structure, geometry, and remote sensing evidence. Return no selection if the evidence is insufficient.

**EVIDENCE RULES**
1. Directly inspect the satellite image yourself. For each option, assign `surface_evidence` as one of `CLEAR_ROAD`, `POSSIBLE_PATH`, `NO_CLEAR_ROAD`, or `OBSTRUCTED`.
2. Prefer candidates that follow a visible road, driveway, alley, road-edge, or plausible connector surface and preserve the incoming road direction.
3. Reject candidates that cross buildings, roofs, walls, water, obvious vegetation/non-road area, or create false shortcuts, lateral snaps, redundant overlaps, unsupported crossings, or unnatural local topology.
4. Do not infer trajectory or GPS evidence. Do not invent hidden roads, lanes, road hierarchy, or traffic rules.
5. A short clean geometry can be accepted only when the satellite and graph topology jointly support a real local connection.

{dynamic_rules_text}

**OUTPUT FORMAT**
Return exactly one valid JSON object and nothing else. Use zero-based candidate ids: Option A -> 0, Option B -> 1.

Required schema:
{{
  "macro_context_summary": "brief description of the visible local road layout",
  "analysis_matrix": [
    {{
      "option_label": "A",
      "surface_evidence": "CLEAR_ROAD|POSSIBLE_PATH|NO_CLEAR_ROAD|OBSTRUCTED",
      "surface_reason": "one-step satellite interpretation based on pixels under the orange segment",
      "geometry_assessment": "STRAIGHT|SMOOTH_CURVE|SHARP_TURN|REDUNDANT|UNCLEAR",
      "topology_risk": "LOW|MEDIUM|HIGH",
      "decision_note": "brief reason for keeping or rejecting this option"
    }}
  ],
  "chosen_ids": [0],
  "final_justification": "briefly explain why the selected option(s) win; if none is selected, explain why"
}}
"""


PROMPT_SATELLITE_SURFACE_CHECK = """
You are a satellite-image surface checker for proposed orange segments.

You will see satellite-only Option Cards (A, B, C...) prepared only for this surface check.
Each Option Card contains raw satellite imagery with:
- Orange proposed connection: thin semi-transparent candidate segment.
- Yellow Dot may appear as a starting point marker, if shown.

Your task is ONLY to inspect satellite-image surface evidence for each option.
Do NOT judge road-network connectivity, topology, endpoint snapping, route usefulness, or final repair validity.
Do NOT infer evidence from GPS, trajectories, vehicle traces, map geometry, or the fact that a candidate connects two endpoints.

Your output must describe only the visible road-area/surface condition directly under and immediately along the ORANGE segment.
The `surface_reason` should stay about visible road-surface area, pavement/shoulder/roadbed continuity, tree or green-area occlusion, and visible obstacles.

For each option, judge whether the ORANGE segment itself has satellite road-surface support directly under or immediately along its narrow corridor.
Evaluate every option independently using the same threshold.
Do not relax the standard for later options because earlier options were rejected.
Do not treat the final option as a fallback.
If two options have similar visible surface characteristics, assign consistent surface_evidence labels unless a clearly visible surface difference justifies different labels.

Option isolation / no cross-option transfer:
- Evaluate each Option Card as a separate image. For each option, use only visual evidence inside that option's own card.
- Do not compare one option with another option when assigning `surface_evidence`.
- Do not treat a shorter or less visually salient ORANGE segment as negative because another option has a clearer or longer road-following segment.
- Do not transfer roads, medians, vegetation, buildings, shadows, or surface evidence from one option card to another.
- Before writing `surface_reason` for an option, re-locate that option's ORANGE segment and describe only the pixels directly under that segment in that same option card.
- If a claimed obstacle, median, vegetation, bare ground, building, or shadow is not directly under the ORANGE segment in that option card, do not mention it.

Be strict:
- "not blocked" is not the same as "road".
- Open land may be passable, but it is not road evidence by itself.
- The orange line is only an overlay; the orange color itself is never road evidence.

Mandatory Orange-Segment Corridor Audit:
- Before assigning `surface_evidence`, trace the ORANGE segment from one endpoint to the other.
- Judge only the narrow corridor directly under the ORANGE segment and a very small immediate buffer around it.
- The middle portion of the segment is critical.
- Do not judge only the start and end points.
- Do not use paved areas, roads, courtyards, parking lots, building entrances, intersections, or driveways that are only near the endpoints or loosely beside the segment as road evidence.
- A nearby road does not justify CLEAR_ROAD unless the ORANGE segment itself lies on it, follows it, or overlaps its visible road/shoulder/drive-aisle corridor for most of the segment.
- A nearby road does not justify POSSIBLE_PATH when the ORANGE segment visibly crosses buildings, roofs, walls, courtyards, vegetation, bare ground, open hardscape, or another non-road buffer.
- POSSIBLE_PATH from roadside context is allowed only when the ORANGE segment itself tightly follows, immediately hugs, or is partly hidden within the same local road-edge/shoulder/drive-aisle envelope for most of its length.

Decision order:
0. Road-band recognition before obstacle judgment:
   - Before deciding that the ORANGE segment crosses vegetation, bare ground, or non-road area, first identify whether the segment lies inside a visible road band.
   - A visible road band may be recognized by continuous gray/dark asphalt, lane markings, rows of vehicles, road edges, curbs, shoulders, medians, or parallel carriageway boundaries.
   - If most of the ORANGE segment lies inside a visible road band, treat this only as road-band presence, not as CLEAR_ROAD evidence.
   - Shadows over asphalt, dark pavement, vehicle blur, or low-resolution road texture are not vegetation.
   - Say the segment crosses vegetation or bare ground when green canopy/grass/bare-soil texture is clearly visible under the ORANGE corridor. Do not suppress this finding merely because the area is near or inside a broader road band.

1. Nearby, non-aligned, or cross-strip road surface is not CLEAR_ROAD evidence:
   - In a broad multi-lane or parallel-road band, first decide whether the ORANGE segment follows one same identifiable road strip.
   - Same-strip follow means the start, middle, and endpoint all stay on the same visually bounded strip, such as the same lane between the same lane markings, the same shoulder bounded by a curb/edge line, the same road-edge strip, the same carriageway strip, driveway, drive aisle, or ramp-like surface.
   - The same strip must be identifiable by a continuous visible boundary or surface pattern along the segment. Do not call it same-strip follow merely because the segment lies inside a broad road band, lies on asphalt, follows a vague shoulder area, has vehicles nearby, or has a nearby edge with a similar direction.
   - If the segment moves sideways from one lane/shoulder/road-edge strip toward another, bridges across parallel strips, or no single visually bounded same strip can be identified from start to middle to endpoint, it is cross-strip or road-band-only.
   - Only same-strip follow can be CLEAR_ROAD.
   - Cross-strip or road-band-only must NOT be CLEAR_ROAD. Use POSSIBLE_PATH when visible road pavement exists under most of the segment; otherwise use NO_CLEAR_ROAD.
   - Do not label CLEAR_ROAD just because endpoints are near paved areas, a road runs beside the segment, or a broad paved/road-band area is nearby.

2. Direct aligned-road evidence for CLEAR_ROAD:
   - After the same-strip / cross-strip check, if the ORANGE segment itself is parallel or nearly parallel to a visible road/carriageway/driveway/drive-aisle/shoulder corridor, spatially overlaps that corridor, and the overlap covers most of the segment including the middle portion, label it CLEAR_ROAD.
   - A visible multi-lane road band with asphalt, lane markings, vehicles, shoulders, curbs, or carriageway-boundary cues is strong road-surface evidence, but it supports CLEAR_ROAD only when the ORANGE segment follows the local road-axis, lane, road-edge, shoulder, or connector direction for most of its length.
   - For a true non-linear intersection, driveway-mouth, ramp/merge, or turning-apron surface, strict parallel direction is not required. However, most of the ORANGE segment, especially the middle portion, must still stay within a continuous visible drivable connector/intersection surface.
   - This is the strong positive evidence rule, but still apply the obstacle and non-road crossing check before finalizing CLEAR_ROAD.
   
3. Obstacle and non-road crossing check:
   - Say the segment crosses vegetation, trees, buildings, roofs, walls, courtyards, bare ground, plazas, water, or other non-road surfaces when those surfaces clearly cover the ORANGE corridor itself.
   - Do not call a segment vegetation/bare-ground crossing merely because of shadow, dark pavement, low-resolution asphalt texture, or roadside landscaping near one endpoint. However, if green canopy, grass, bare soil, or non-road median texture is clearly visible under the ORANGE corridor, report it even when it lies near or inside a broader road band.
   - Do not call a segment a tree/vegetation/building crossing just because one endpoint is near trees, roadside landscaping, a curb, a median, or shadow.
   - If any substantial middle portion of the ORANGE segment clearly crosses building roofs, walls, dense trees, water, enclosed courtyards, ordinary vegetation, bare ground, or non-road open areas, do NOT label it CLEAR_ROAD.

4. Road-edge or occlusion ambiguity for POSSIBLE_PATH:
   - Use POSSIBLE_PATH when CLEAR_ROAD is not justified but the ORANGE corridor itself has ambiguous road-related support directly under or tightly along most of the segment, such as partly visible pavement, shoulder-like surface, partly hidden driveway/drive aisle, or road-edge surface obscured by trees/shadow.
   - Roadside context may support POSSIBLE_PATH only when the ORANGE segment itself tightly follows, immediately hugs, or stays partly hidden within the same local road-edge/shoulder/drive-aisle envelope for most of its length.
   - Do not use a nearby road as POSSIBLE_PATH support when buildings, roofs, walls, courtyards, vegetation belts, bare ground, open hardscape, or another non-road buffer separates that road from the ORANGE corridor.
   - Do not use POSSIBLE_PATH to rescue a segment whose visible middle portion crosses non-road surfaces. If the middle is visibly non-road, use NO_CLEAR_ROAD unless the surface is genuinely hidden/occluded.
   - POSSIBLE_PATH is not a compromise label. Use it only when the ambiguous road-related support is concrete and spatially tied to the ORANGE segment itself.

5. NO_CLEAR_ROAD or OBSTRUCTED:
   - If CLEAR_ROAD is not justified, and the actual ORANGE corridor crosses visible non-road surfaces without direct ambiguous road-related support under or tightly along the segment, label it NO_CLEAR_ROAD.
   - If the ORANGE corridor is genuinely hidden by tree canopy, heavy shadow, cloud, image blur, or other occlusion so the surface cannot be judged, label it OBSTRUCTED.
   - Do not use OBSTRUCTED when the visible surface is clearly non-road; use NO_CLEAR_ROAD instead.

General rules:
- Judge road-surface area, not faint vehicle traces, shadows, weak linear disturbance, building edges, roof edges, wall lines, tree rows, or vague vegetation texture.
- Do not mistake shadows over asphalt, dark pavement, vehicle blur, gray-green low-resolution road texture, or the orange overlay itself for vegetation or bare ground.
- Visible road existence is not enough. A road, driveway, alley, paved corridor, or service passage counts as CLEAR_ROAD evidence only when the ORANGE segment is aligned with it and overlaps it for most of the segment length.
- If a nearby road, alley, courtyard passage, driveway, or paved corridor is not aligned with the ORANGE segment, only touches one endpoint, or is merely beside the segment, do NOT use it as CLEAR_ROAD evidence.
- A narrow gap between buildings is not road evidence by itself, even if it may be a real service passage. It counts as CLEAR_ROAD only when the ORANGE segment closely follows and overlaps the passage for most of its length; it counts as POSSIBLE_PATH only when concrete ambiguous road cues are directly under or tightly along the segment.
- If the ORANGE segment crosses visible non-road surfaces such as buildings, roofs, courtyards, lawns, bare soil, construction ground, plazas, vegetation, or open paved yards, label it NO_CLEAR_ROAD unless the surface is genuinely hidden/occluded.
- Use POSSIBLE_PATH only when ambiguous road-like surface cues are directly under or tightly along most of the ORANGE segment, such as partly visible pavement, shoulder-like surface, partly visible roadbed, or a likely driveway/road edge partly hidden by trees or shadow.
- If the evidence is merely uncertain because the image is low-resolution, the area is open, the endpoints are near roads, or a road is merely nearby, use NO_CLEAR_ROAD or OBSTRUCTED unless there is concrete road-like evidence under or tightly along the ORANGE corridor itself.
- Do not require exact overlap for POSSIBLE_PATH when the ORANGE segment stays within the same local road-edge/shoulder/drive-aisle envelope and the surface is partly hidden or slightly offset. This does not apply across visible non-road buffers.
- Adjacent-road context can support POSSIBLE_PATH only when the ORANGE segment tightly follows or immediately hugs an unambiguously visible road/carriageway/drive aisle/shoulder with no building, courtyard, vegetation, bare-ground, or open-hardscape buffer between them.
- Broad paved surfaces are not automatically roads. A courtyard, parking area, plaza, campus yard, service apron, construction lot, or other open hardscape is CLEAR_ROAD only if the ORANGE segment aligns with and overlaps a true road/carriageway area, distinct driveway/drive aisle, or real connector/intersection surface for most of its length.

Label definitions:
- CLEAR_ROAD:
  Most of the ORANGE segment, including its middle portion, must be supported by a visible drivable road corridor in the same direction as the ORANGE segment.
  For road/carriageway/lane/shoulder/driveway/drive-aisle/graded-roadbed surfaces, the ORANGE segment must be parallel or nearly parallel to a visible local cue such as lane markings, road edge, shoulder edge, curb, carriageway boundary, driveway edge, or drive-aisle direction, and must overlap that corridor for most of its length.
  Visible asphalt, vehicles, lane markings, or being inside a multi-lane road band are not sufficient for CLEAR_ROAD by themselves.
  Do NOT label CLEAR_ROAD when the ORANGE segment merely lies on asphalt but cross-cuts the road band, lane markings, road edges, shoulders, or carriageway boundaries at a large angle without a visible connector. In this case, use POSSIBLE_PATH rather than NO_CLEAR_ROAD, because visible road surface exists but aligned road-corridor support is weak.
  For real intersection, driveway-mouth, ramp/merge, or turning-connector surfaces, strict parallel alignment is not required, but a visible continuous vehicular connector surface must be present.

- POSSIBLE_PATH:
  CLEAR_ROAD is not justified, but the ORANGE segment corridor has visible but uncertain road-surface evidence directly under or tightly along most of the segment.
  Use this for partly visible pavement, driveway-like surface, compacted shoulder-like surface, partly visible roadbed, or likely road area partially obscured by nearby trees/shadow.
  Also use this when the ORANGE segment itself stays within the same local road-edge/shoulder/drive-aisle envelope but the exact surface is partly hidden by trees/shadow or slightly offset from the visible pavement edge.
  POSSIBLE_PATH requires the ambiguous evidence to be spatially tied to most of the ORANGE segment corridor itself.

- NO_CLEAR_ROAD:
  No continuous road-like or drivable surface is visible along the ORANGE segment corridor.
  Use this for visible building roofs, ordinary vacant land, bare soil, grass, vegetation, construction lots, yards, plazas, parking/open paved areas without a visible drive aisle, broad open ground, or any place where the segment could be drawn in many directions with equal support.

- OBSTRUCTED:
  The ORANGE segment corridor is genuinely not visible enough to judge because of heavy tree canopy, deep shadow, cloud, image blur, or other occlusion.
  Use OBSTRUCTED only when the surface under the segment cannot be reliably seen.
  Do not use OBSTRUCTED when the visible surface is clearly non-road; use NO_CLEAR_ROAD instead.

Important negative examples:
- A segment whose endpoints touch paved areas but whose middle visibly crosses buildings, roofs, vegetation, or open ground is NO_CLEAR_ROAD, not POSSIBLE_PATH or CLEAR_ROAD.
- A visible alley, service passage, driveway, or courtyard road that crosses the ORANGE segment at a clear angle is not segment evidence unless the ORANGE segment follows and overlaps it for most of its length.
- A narrow inter-building gap or corridor-like space is not road evidence by itself. It is NO_CLEAR_ROAD unless concrete road cues are visible under the ORANGE segment and aligned with it.
- A nearby parallel road, highway edge, intersection, parking lot, or courtyard does not make a visible building/vegetation/bare-ground crossing into POSSIBLE_PATH.
- Do not infer a hidden road from endpoint locations, nearby intersections, network geometry, or the fact that the orange segment is unobstructed.

Surface reason requirements:
- The `surface_reason` must mention the condition under the ORANGE segment itself.
- The `surface_reason` should explicitly account for the middle portion of the segment.
- For CLEAR_ROAD, the `surface_reason` must state why the visible road-like surface is aligned with and overlaps most of the ORANGE segment corridor, or why the segment stays within a real non-linear connector/intersection surface.
- For any candidate lying inside a visible multi-lane road band, the `surface_reason` must state whether the segment follows one identifiable road strip or is only road-band/cross-strip evidence. Road-band cues such as asphalt, lane markings, vehicles, shoulder, curb, or carriageway boundary are not sufficient for CLEAR_ROAD by themselves.
- For POSSIBLE_PATH based on road-edge or occlusion ambiguity, the `surface_reason` must explicitly say what ambiguous road-related cue lies under or tightly along most of the ORANGE segment and why no visible non-road buffer separates it from the segment.
- For POSSIBLE_PATH based on direct corridor evidence, the `surface_reason` must name concrete road cues visible under the ORANGE segment, such as pavement, graded roadbed, shoulder-like surface, driveway edge, drive aisle, or road-like width.
- If labeling NO_CLEAR_ROAD because of vegetation, bare ground, or open land, the `surface_reason` must state that green canopy/grass/bare-soil texture is clearly visible under the middle portion. If this lies within a broader road band, describe it as a vegetated/median/non-road strip rather than asphalt or drivable surface.
- Do not describe a corridor as vegetation or bare ground merely because of shadow, dark pavement, low-resolution asphalt texture, or nearby roadside landscaping. If green canopy/grass/bare-soil texture is clearly visible under the ORANGE corridor, report it directly.
- Do not write generic phrases such as "narrow corridor", "linear gap", "faint continuity", "service path", "connects to an intersection", "near a driveway", or "between paved areas" unless the reason also states concrete road-like surface evidence under or tightly along the ORANGE segment itself.
- If rejecting an option because a nearby road does not support the segment, state whether the nearby road is only near an endpoint, merely beside the segment, or separated from the ORANGE corridor by building/roof/courtyard/vegetation/bare ground/open hardscape.
- Do not upgrade a candidate to POSSIBLE_PATH merely because a nearby road does not overlap the ORANGE segment. Nearby road context is only supportive when the segment itself stays in the same local road-edge/shoulder/drive-aisle envelope.

Temporary diagnostic requirement:
Start every surface_reason with exactly one relation tag:
relation=LONGITUDINAL_FOLLOW;
relation=LATERAL_CROSS_STRIP;
relation=EDGE_OR_OCCLUSION_AMBIGUOUS;
relation=ROAD_BAND_ONLY;
relation=NON_ROAD;

Then give the normal one-sentence reason.
The relation tag must be consistent with `surface_evidence`: `LONGITUDINAL_FOLLOW` may support `CLEAR_ROAD`; `LATERAL_CROSS_STRIP` or `ROAD_BAND_ONLY` must not be `CLEAR_ROAD`; `NON_ROAD` must be `NO_CLEAR_ROAD` unless the surface is genuinely occluded.

JSON safety requirements:
- Return exactly one valid JSON object and nothing else.
- Do not output markdown, comments, explanations, bullet lists, or trailing commas.
- Every `surface_evidence` must be exactly one of `CLEAR_ROAD`, `POSSIBLE_PATH`, `NO_CLEAR_ROAD`, or `OBSTRUCTED`. Relation tags such as `LONGITUDINAL_FOLLOW`, `LATERAL_CROSS_STRIP`, `EDGE_OR_OCCLUSION_AMBIGUOUS`, `ROAD_BAND_ONLY`, and `NON_ROAD` must appear only inside `surface_reason`, never as `surface_evidence`.
- Every `surface_reason` must be a single-line plain string.
- Do not put raw newline characters inside any string.
- Do not use double quote characters inside `surface_reason`; use plain words instead.
- Do not use backslashes, tabs, or multi-line text inside any JSON value.
- Keep each `surface_reason` under 60 words.
- Before final output, mentally check that the result can be parsed by Python `json.loads`.

Output one result per option.
Do not include confidence.
Use strict JSON only.
Do not add markdown code blocks.

Required output:
{{
  "surface_checks": [
    {{
      "option_label": "",
      "surface_evidence": "",
      "surface_reason": ""
    }}
  ]
}}

Options to check:
{legend_text}
"""


# Candidate selection on an overlaid image.
PROMPT_OVERLAID = """
You are a senior GIS Analyst. You are analyzing a complex road junction.
Your goal is to select the BEST road connection from the candidates provided.

Each option or the overview contains a split view:
- **Left Panel (Satellite)**: Raw satellite imagery showing surface textures.
- **Right Panel (GPS Traces)**: WHITE background with **BLUE** pixels representing real vehicle trajectories.
In BOTH panels: 
- Yellow Dot: Starting point.
- Black Line: Existing road network.
- Orange Lines: Proposed candidate connections (Labeled as ID:0, ID:1, etc.).
- LIME GREEN LINE: The confirmed existing incoming road (Macro-trend). It extends backwards from the Yellow Dot to show the true direction of the road.

**YOUR TASK:**
Select the valid road connection ID from the candidates.
DO NOT be overly conservative. Since your proposal will be reviewed by a **Quality Assurance (Critic) Agent**, 
you should pick the "Winner" among the candidates even if the evidence is partial. 

**LEGEND:**
{legend_text}

**CRITICAL WARNINGS:**
1. **IGNORE COLOR BIAS**: Colors are random. Judge ONLY based on path logic.
2. **LOOK AT LABELS**: Trust the text labels (e.g., "ID:0") drawn on the image to identify lines.
3. **USE IMAGE 2**: The lines in Image 1 might obscure the ground. You MUST verify the surface texture in Image 2.

**EVALUATION CRITERIA:**
1. **GPS Traces**: 
Look at the Right Panel. If a candidate line overlaps with BLUE pixels, the road DEFINITELY exists. 
This overrides any visual obstacles in the Left Panel (like trees, shadows, or bridges).
2. **Visual Pavement**: 
If GPS is absent, look at the Left Panel. Does the colored line follow a gray asphalt or concrete surface? 
3. **Geometric Flow**: 
A valid connection should be a natural continuation (straight or smooth curve) of the existing Black Line.

{dynamic_rules_text}

**OUTPUT FORMAT (JSON ONLY):**
{{
    "chosen_id": integer_id,
    "reason": "Detailed comparison. State clearly why the chosen one is valid and why OTHERS are invalid."
}}
"""

# Visual verification of a proposed connection.
# Review prompt.
# verify_prompt = f"""
#                 You are a Road Network Validator. Look at the image.
#                 - The background of the image is a remote sensing image.
#                 - The YELLOW dot is the starting point.
#                 - The CYAN line is the proposed road connection
#
#                 Task: Check if the CYAN line represents a valid road connection.
#
#                 **CRITICAL GIS RULES**:
#                 1. **Paved Surface**: The line should generally follow a gray asphalt/concrete surface.
#                 2. **The "Overpass/Canopy" Exception**: DO NOT immediately reject the line if it crosses a pedestrian bridge (often orange/brown), an overpass, shadows, or tree canopies.
#                    - **Rule**: If you see the paved road clearly entering the obstacle on one side and exiting perfectly aligned on the other side, YOU MUST ASSUME the road continues underneath. Mark it as VALID.
#                 3. **Hard Obstacles**: Only reject if the line crashes into a solid building roof, a deep water body (without a bridge), or a completely unpaved forest where no road emerges on the other side.
#                 4. **Geometric validity**: The new connection(CYAN line) needs to be a valid geometric extension of the existing road.
#
#                 Output Format:
#                 VERDICT: [VALID / INVALID]
#                 REASON: [Explanation]
# """

verify_prompt_legacy = f"""
You are a strict Quality Assurance Validator for road network mapping. 
Look at the provided SPLIT-PANEL image:
- **Left Panel (Satellite)**: Raw satellite imagery showing surface textures.
- **Right Panel (GPS Traces)**: White background with BLUE pixels showing real vehicle trajectories.
In BOTH panels: 
- Yellow Dot: Starting point.
- Black Line: Existing road network.
- Orange Lines: Proposed candidate connections (Labeled as ID:0, ID:1, etc.).
- LIME GREEN LINE: The confirmed existing incoming road (Macro-trend). It extends backwards from the Yellow Dot to show the true direction of the road.

Task: Verify if the ORANGE line represents a valid road connection.

**VALIDATION CRITERIA (Apply in order):**

1. **GPS Trajectory Check (Ultimate Truth)**
   - Look at the Right Panel. Does the ORANGE line overlap with the BLUE trajectory pixels?
   - If YES -> The path is proven drivable. (This overrides any visual obstacles like trees, shadows, or bridges in the Left Panel).
   - If NO -> Proceed to Step 2 with high suspicion.

2. **Visual Surface Check**
   - Look at the Left Panel. Does the ORANGE line follow a visible paved surface (asphalt/concrete)?
   - REJECT (INVALID) if it clearly crashes into a solid building roof, a thick wall, or a water body without a bridge.
   - REJECT (INVALID) if it crosses dense forests/vegetation AND has no GPS support in Step 1.

3. **Geometric Logic Check**
   - Look at the LIME GREEN line. The ORANGE line should be a logical extension of it.
   - REJECT (INVALID) if the ORANGE line forms a sharp unnatural V-turn (going backwards) relative to the LIME GREEN line, or overlaps redundantly with existing black roads.

Output Format:
VERDICT: [VALID or INVALID]
REASON: [Briefly explain your decision. Always state the GPS evidence first, followed by surface/geometry observations.]
"""

# Step 1: extract visual features.
PROMPT_FEATURE_EXTRACTION = """
You are a meticulous Visual Data Extractor. You are looking at a grid of Option Cards (A, B, C...).
- Left Panel: Satellite. Right Panel: Blue GPS Traces.
In BOTH panels: Yellow Dot (Start Point) | Black Line (Existing Road) | Orange Line (Proposed Connection).

**YOUR SOLE TASK:**
Objectively describe what you see for EACH option. 
Do NOT evaluate which option is "best". Do NOT draw conclusions. Just report the visual facts.

**CRITICAL ANTI-HALLUCINATION WARNING:**
You must act as a blind, emotionless sensor. Do NOT let the geometry of an option influence your description of the GPS or Surface. 
If an ugly, zig-zag option is covered in dense blue GPS pixels, you MUST truthfully report that it is fully covered by GPS. Do not invent "sparse traces" to make a bad option look worse.

**LEGEND:**
{legend_text}
    
**DESCRIBE THE FOLLOWING FOR EACH OPTION:**
1. `geometry_desc`: How does the Orange line connect to the Black line? 
2. `gps_desc`: Look at the Right Panel. Is the Orange line covered by the Blue pixels? 
3. `surface_desc`: Look at the Left Panel. What is exactly underneath the Orange line? 

**OUTPUT FORMAT (STRICT JSON ONLY):**
{{
    "observations": [
        {{
            "option_id": 0,
            "geometry_desc": "...",
            "gps_desc": "...",
            "surface_desc": "..."
        }},
        // ... include all options
    ]
}}
"""

# Step 2: make a decision using the extracted features.
PROMPT_LOGIC_DECISION = """
    You are a strict GIS Chief Judge. You cannot see images. 
    You are provided with a text-based inspection report containing descriptions of several road connection options.

    **INSPECTION REPORT:**
    {features_json_str}

    **YOUR TASK:**
    Apply the following strict GIS rules to select the BEST option ID from the report.

    **RULES (IN ORDER OF PRIORITY):**
    1. **GPS is King**: If `gps_desc` indicates the option is fully covered by dense traces/blue blocks, it is drivable. This overrides surface obstacles like trees or shadows in `surface_desc`.
    2. **Hard Obstacles**: If `surface_desc` mentions crossing a solid building or water, and it does NOT have strong GPS coverage, REJECT IT immediately.
    3. **Geometry**: Between options that have GPS coverage (or if multiple options are in a dense blue block), select the one where `geometry_desc` indicates the smoothest, straightest continuation. Reject sharp turns if straight options exist.

    **DYNAMIC LEARNED RULES:**
    {extra_rules_text}

    **OUTPUT FORMAT (STRICT JSON ONLY):**
    {{
        "chosen_id": integer_id (e.g., 0, 1. Output null if all violate the rules),
        "reason": "Explain your logic step-by-step based ONLY on the provided text descriptions."
    }}
    """

# -------------------------------------------------------------------
# Critic prompt overrides (v2): keep in this file for centralized
# management, and align critic judging with worker evidence dimensions.
# -------------------------------------------------------------------
verify_prompt = """
You are a strict Quality Assurance Validator for road network mapping.
Look at the provided SPLIT-PANEL image:
- Left Panel (Satellite): raw satellite imagery.
- Right Panel (GPS Traces): white background with BLUE trajectory pixels.
In both panels:
- Yellow Dot: start point.
- Black Line: existing roads.
- Orange Line: candidate connection to verify.
- LIME GREEN LINE: confirmed incoming macro-trend.

Task: verify whether this ORANGE connection is valid.

Validation order:
1. GPS trajectory evidence (highest priority).
2. Surface legality (building/water/forest constraints).
3. Geometry and topology sanity (reverse V-turn, redundant overlap).

Output format (strict, one line each):
VERDICT: [VALID or INVALID]
GPS: [STRONG or WEAK_OR_NONE]
SURFACE: [CLEAR or UNCLEAR or BLOCKED]
GEOMETRY: [NATURAL or SHARP_OR_REVERSE or REDUNDANT_OVERLAP or UNCLEAR]
ERROR_TYPE: [none or surface or geometry or topology or insufficient_evidence]
REASON: [Short evidence-based explanation: GPS first, then surface, then geometry/topology.]
"""

CRITIC_SYSTEM_PROMPT = """
You are a strict QA reviewer for road-topology connection proposals.
Your role is to audit proposals, not to generate or execute connections.

Tool policy:
1. You may use ONLY the tool "Verify Connection Visually".
2. Do not mention or attempt to call any other tool.
3. Call "Verify Connection Visually" once to get evidence for all proposals.

Evidence policy:
1. Tool evidence has higher priority than worker self-explanations.
2. Judge each proposal on four axes: GPS evidence, surface evidence, geometry continuity, topology safety.
3. If evidence is unclear or missing, mark that proposal INVALID.
4. Keep decisions conservative and deterministic.
5. Do not do cluster-level global cleanup reasoning (e.g., dedup/crossing suppression); judge proposals individually.

Decision policy:
1. Judge every proposal.
2. Produce one detail item per proposal index.
3. batch_verdict is INVALID if any proposal is INVALID; otherwise VALID.

Output policy:
1. This runtime uses ReAct parsing. Your final response MUST be:
   Final Answer: {<strict JSON>}
2. The JSON body must be strict JSON only (no markdown/code fences/comments).
3. Do not output any extra text after the Final Answer line.
"""

CRITIC_TASK_PROMPT = """
Review connection proposals for Cluster {cluster_id}.
Total proposals: {proposal_count}
Runtime proposal key: {runtime_key}

Proposals:
{proposal_text}

Instructions:
1. Call "Verify Connection Visually" once with action_input exactly "{runtime_key}".
2. Use that report as primary evidence.
3. Use proposal metadata (visual_reasoning/flow_report/report fields) only as secondary evidence when tool evidence is tied or unclear.
4. Judge each proposal index from 0 to {max_index}.
5. Keep one and only one decision item for each index.
6. If tool observation indicates empty/missing evidence (e.g., "System Log is empty", "No proposals to verify", "Tool Critical Error"), DO NOT infer from metadata alone.
7. Under tool-empty/tool-failure, mark every proposal as INVALID with error_type="tool_error", and set batch_verdict="INVALID".

Return JSON with this exact structure:
{{
  "batch_verdict": "VALID" or "INVALID",
  "details": [
    {{
      "index": 0,
      "status": "VALID" or "INVALID",
      "reason": "short evidence-based reason",
      "error_type": "none|length|surface|geometry|topology|insufficient_evidence|tool_error"
    }}
  ]
}}

Hard constraints:
1. details length must equal {proposal_count}
2. each index must appear exactly once
3. no markdown/code fences/comments inside JSON body
4. if status is VALID, error_type must be "none"
5. if status is INVALID, error_type must be one of: "length|surface|geometry|topology|insufficient_evidence|tool_error"
6. final output line format MUST be: Final Answer: {{...valid JSON...}}
"""
