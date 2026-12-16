from typing import List
from loguru import logger

from langchain_openai import ChatOpenAI
from langchain.agents import initialize_agent, AgentType
from langchain.agents import Tool
from langchain.memory import ConversationSummaryMemory
from topomap_agent.callback_handler import create_file_callback
from langchain.prompts import ChatPromptTemplate, PromptTemplate
from topomap_agent.map_output_parse import MapOutputParse
from topomap_prompts.road_prompts import get_reflexion_input
from topomap_prompts.road_prompts import (
    SYSTEM_MESSAGE_PREFIX,
    SYSTEM_MESSAGE_SUFFIX,
    HUMAN_MESSAGE,
    HANDLE_PARSING_ERROR,
    AGENT_MESSAGE
)
from topomap_prompts.road_prompts import (
    REFLEXION_TASK_TEMPLATE,
    BASIC_ROAD_RULES
)


class TopoMapAgent:
    def __init__(self, env, llm: ChatOpenAI, tools: List[Tool], verbose: bool = True) -> None:
        self.env = env
        self.llm = llm
        self.output_parser = MapOutputParse(env=env, llm=llm)

        # callback
        self.file_callback = create_file_callback('./agent.log')

        self.tools = []
        for ins in tools:
            # Registered tools expose their names and descriptions through inference.
            func = getattr(ins, 'inference')
            self.tools.append(
                Tool(name=func.name, description=func.description, func=func)
            )

        self.memory = ConversationSummaryMemory(
            llm=self.llm,
            output_key="output",
        )
        self.agent = initialize_agent(
            tools=self.tools,
            llm=self.llm,
            agent=AgentType.CHAT_ZERO_SHOT_REACT_DESCRIPTION,
            verbose=verbose,
            memory=self.memory,
            agent_kwargs={
                'system_message_prefix': SYSTEM_MESSAGE_PREFIX,
                'system_message_suffix': SYSTEM_MESSAGE_SUFFIX,
                'human_message': HUMAN_MESSAGE,
                # 'format_instructions': FORMAT_INSTRUCTIONS,
            },
            handle_parsing_errors=True,
            max_iterations=8,
            early_stopping_method="generate",
            return_intermediate_steps=True,
        )

    def agent_run(self, sim_step: float, last_step_action, last_step_explanation):
        """Agent Run
        """
        logger.info(f"SIM: Decision at step {sim_step} is running:")
        prompt_templete = PromptTemplate.from_template(AGENT_MESSAGE)
        custom_message = prompt_templete.format(
            sim_step=sim_step,
            last_step_action=last_step_action,
            last_step_explanation=last_step_explanation
        )
        llm_response = self.agent.run(
            custom_message,
            callbacks=[self.file_callback]
        )
        # result = self.output_parser.parser_output(llm_response)

        self.memory.clear()
        return llm_response

    def run_reflexion_trial(self, cluster_id, global_memory):
        """Run a cluster trial with the current set of learned rules."""
        # Build the task from the current memory.
        goal_prompt = get_reflexion_input(cluster_id, global_memory)

        return self.agent.invoke({"input": goal_prompt}, return_only_outputs=False)
