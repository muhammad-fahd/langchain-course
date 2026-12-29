from typing import List

from pydantic import BaseModel, Field

from sources_module.Source import Source


class AgentResponse(BaseModel):
    """
    Schema for the response from the agent.
    """

    answer: str = Field(description="The answer from the agent for query")
    sources: List[Source] = Field(
        default_factory=list, description="List of sources used to generate the answer"
    )
