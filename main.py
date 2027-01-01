from dotenv import load_dotenv

from search_by_tavily_module import search_by_tavily
from writing_raw_func_tools import agent_execution as raw_agent_execution
from writing_react_prompt_tool import agent_execution as reAct_agent_execution
from writing_tools import agent_execution
from rag_module import ingestion
from rag_module import retreval

load_dotenv()

if __name__ == "__main__":
    retreval.retreive()
    # ingestion.ingest()
    # reAct_agent_execution.run_agent("What is the price of any laptop after applying gold discount?")
    # raw_agent_execution.run_agent("What is the price of any laptop after applying gold discount?")
    # agent_execution.run_agent("What is the price of any laptop after applying gold discount?")
    # search_by_tavily.search_by_tavily()
    # lcel_hello_world_app()
