from dotenv import load_dotenv
from search_by_tavily_module import search_by_tavily
from writing_tools import agent_execution

load_dotenv()

if __name__ == "__main__":
    agent_execution.run_agent("What is the price of any laptop after applying gold discount?")
    # search_by_tavily.search_by_tavily()
    # lcel_hello_world_app()
