from langchain_core.messages import HumanMessage, SystemMessage
from utils.read_config import load_from_config, save_to_config

REFLEXION_SYSTEM_PROMPT = """
You are an advanced Map Topology Optimization Critic.
You are reviewing the logs of an autonomous agent attempting to fix disconnected roads in a vector map.

The agent's goal is to find valid connections between isolated road nodes using satellite imagery analysis.
However, the agent's proposed connections were REJECTED by the system validator.

Your task is to:
1. Analyze the "Failure Context" (System Feedback) and the "Agent's Trajectory".
2. Identify WHY the agent failed (e.g., proposed edges too long, low visual confidence, hallucination, ignoring rules).
3. Devise a concise, actionable **GENERAL RULE** or **STRATEGY** to avoid this mistake in the next attempt.

Format your output exactly as:
Rule: <Your concise rule here>

Previous Connection:
{connection}

Evaluation Error:
{error_msg}

New Plan:
"""

# Show examples of the expected reflection format.
FEW_SHOT_EXAMPLES = """
Example 1:
[Context]: Cluster 5 proposals rejected.
[System Error]: Proposal 0 rejected: Connection length 650m exceeds limit (300m).
[Agent Trajectory]: Thought: "I see a faint line..." -> Action: Analyze... -> Result: [Long connection]
[Reflection]:
Rule: Strictly verify the distance of proposed connections; do not propose edges longer than 300 meters as they are likely long-distance hallucinations.

Example 2:
[Context]: Cluster 12 proposals rejected.
[System Error]: Proposal rejected: Low confidence visual reasoning ("unsure if road exists").
[Agent Trajectory]: The agent noted "tree coverage makes it unclear" but proposed the connection anyway.
[Reflection]:
Rule: If visual evidence is obstructed by trees or shadows and confidence is low, do not propose a connection; it is better to skip than to introduce noise.

Example 3:
[Context]: Cluster 8 proposals rejected.
[System Error]: Proposal rejected: Connection creates a sharp angle (10 degrees) with existing road.
[Agent Trajectory]: Agent connected a dead-end back to its own parent edge.
[Reflection]:
Rule: Avoid connecting nodes that create sharp "V" shapes or U-turns; ensure connections follow a natural, smooth geometric flow.
"""

MAX_TRIALS = 3


class ReflexionManager:
    def __init__(self, llm):
        """Reuse the Qwen client supplied by the main workflow."""
        self.llm = llm

    def generate_reflection(self, cluster_id: str, error_msg: str, trajectory: str, existing_memory: list) -> str:
        """Generate a rule from the latest review and previous trial history."""

        # Include previous rules to avoid duplicate feedback.
        memory_context = ""
        if existing_memory:
            memory_context = "\n[Existing Rules to refine/add to]:\n"
            for i, m in enumerate(existing_memory):
                memory_context += f"{i + 1}. {m}\n"

        user_query = f"""
        {FEW_SHOT_EXAMPLES}

        --- Current Failure Case ---
        [Cluster ID]: {cluster_id}
        [System Error]: {error_msg}
        [Agent Trajectory Summary]: 
        {trajectory}

        {memory_context}

        Based on the above, generate a NEW, non-duplicate Rule.
        """

        messages = [
            SystemMessage(content=REFLEXION_SYSTEM_PROMPT),
            HumanMessage(content=user_query)
        ]

        try:
            response = self.llm.invoke(messages)
            content = response.content.strip()

            # Ensure each stored rule starts with "Rule:".
            if "Rule:" in content:
                content = content[content.find("Rule:"):]
            else:
                content = f"Rule: {content}"

            return content

        except Exception as e:
            print(f"[Reflexion Error] LLM generation failed: {e}")
            return "Rule: Be extra careful with visual verification and geometric constraints."