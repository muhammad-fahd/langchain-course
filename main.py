from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from langchain_tavily import TavilySearch
from typing import List
from pydantic import BaseModel, Field

load_dotenv()

class Source(BaseModel):
    """
    Schema for a source of information for agent.
    """
    url: str = Field(description="The URL of the source")

class AgentResponse(BaseModel):
    """
    Schema for the response from the agent.
    """
    answer: str = Field(description="The answer from the agent for query")
    sources: List[Source] = Field(default_factory=list, description="List of sources used to generate the answer")


def search_by_tavily():

    llm = ChatOpenAI(temperature=0, model="gpt-5.2-2025-12-11")
    tools = [TavilySearch()]
    agent = create_agent(model=llm, tools=tools, response_format=AgentResponse)

    response = agent.invoke(
        {
            "messages": HumanMessage(
                content="Search for 3 job postings for an ai engineer using langchain in the bay area on linkedin and list their details"
            )
        }
    )

    print("Response:")
    print(response)


def main():

    information = """
    Elon Musk is a technology entrepreneur, investor, and engineer. 
    He is the founder, CEO, and chief engineer of SpaceX; early investor, CEO, and product architect of 
    Tesla, Inc.; founder of The Boring Company; co-founder of Neuralink; and co-founder and initial co-chairman of OpenAI.
    """

    summary_template = """
    Given the information {information} about a person I want you to create:
    1. A short summary
    2. Two interesting facts about the person
    3. Top businees advice from the person
    """

    summary_prompt_template = PromptTemplate(
        input_variables=["information"], template=summary_template
    )

    llm = ChatOpenAI(temperature=0, model="gpt-5.2-2025-12-11", max_tokens=200)
    chain = summary_prompt_template | llm

    response = chain.invoke({"information": information})

    print("Summary:")
    print(response.content)


if __name__ == "__main__":
    search_by_tavily()
    # main()
