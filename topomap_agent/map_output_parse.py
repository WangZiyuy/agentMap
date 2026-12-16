from langchain.schema import OutputParserException
from langchain.output_parsers import ResponseSchema
from langchain.output_parsers import StructuredOutputParser
from langchain.prompts import ChatPromptTemplate, HumanMessagePromptTemplate
from typing import Any
import re
import json


class MapOutputParse:
    def __init__(self, env, llm):
        self.env = env
        self.llm = llm
        self.final_parse_output = None

        self.response_schemas = [
            ResponseSchema(
                name="action", description="The tool name, such as Analyze Cluster Connections."),
            ResponseSchema(
                name="action_input", description="The tool input, such as a cluster ID."),
            ResponseSchema(
                name="explanation", description="Explanation of why this action is being taken.")
        ]
        self.output_parser = StructuredOutputParser.from_response_schemas(self.response_schemas)
        self.format_instructions = self.output_parser.get_format_instructions()

    def parser_output(self, final_results: str) -> list[dict[str, Any]]:
        prompt_template = ChatPromptTemplate(
            messages=[
                HumanMessagePromptTemplate.from_template(
                    "Parse the problem response follow the format instruction.\n"
                    "Response: {answer}\n format_instructions:{format_instructions}"
                )
            ],
            input_variables=["answer"],
            partial_variables={"format_instructions": self.format_instructions}
        )
        custom_message = prompt_template.format_messages(
            answer=final_results,
        )
        output = self.llm(custom_message)
        self.final_parsered_output = self.output_parser.parse(output.content)

        return self.final_parsered_output
