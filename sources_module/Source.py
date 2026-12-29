from pydantic import BaseModel, Field


class Source(BaseModel):
    """
    Schema for a source of information for agent.
    """

    url: str = Field(description="The URL of the source")
