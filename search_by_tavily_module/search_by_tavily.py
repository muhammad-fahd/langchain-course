from langchain.agents import create_agent
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
from langchain_tavily import TavilySearch

from respons_module.AgentResponse import AgentResponse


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
