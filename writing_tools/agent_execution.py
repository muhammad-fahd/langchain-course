from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from writing_tools.agent_loop import get_product_price, apply_discount
from langsmith import traceable
from dotenv import load_dotenv

load_dotenv()

MAX_ITERATIONS = 5  # Maximum number of iterations for the agent loop
MODEL_NAME = "gpt-5.2-2025-12-11" # Replace with your desired model name

@traceable(name="A tool bind run", run_type="chain")
def run_agent(question: str):
    tools = [get_product_price, apply_discount]

    tools_dict = {tool.name: tool for tool in tools}

    llm = init_chat_model(model=MODEL_NAME)

    llm__with_tools = llm.bind_tools(tools)

    print(f"Question:: {question}")
    print("*" * 60)

    messages = [
        SystemMessage(
            content=(
                "You are a helpful shopping assistant. You have access to product catalog tool and a discount tool. \n"
                #"STRICT RULES - you must follow these exactly: \n"
                #"1. Never guess or assume any product price. You must call get_product_price to get the real price.\n"
                #"2. Only call apply_discount AFTER you have received a price from get_product_price. Pass the exact price returned by get_product_price, do NOT pass a made-up number.\n"
                #"3. NEVER calculate discount yourself using math. Always use the apply_discount tool. Ask them which tier to use - do NOT assume one."
            )
        ),
        HumanMessage(
            content=question
        )
    ]

    for iteration in range(1, MAX_ITERATIONS+1):
        print(f"\n--------- Iteration: {iteration} ------------")
        
        ai_message = llm__with_tools.invoke(messages)

        tool_calls = ai_message.tool_calls

        if not tool_calls:
            print(f"Final answer: {ai_message.content}")
            return ai_message.content

        tool_call = tool_calls[0]
        tool_name = tool_call.get("name")
        tool_args = tool_call.get("args")
        tool_call_id = tool_call.get("id")

        print(f" [Tool selected] {tool_name} with args: {tool_args}")

        tool_to_use = tools_dict.get(tool_name)

        if tool_to_use is None:
            raise ValueError(f"Tool '{tool_name}' not found")

        observation = tool_to_use.invoke(tool_args)

        print(f"  [Tool Results]  {observation}")

        messages.append(ai_message)
        messages.append(
            ToolMessage(
                content=str(observation),
                tool_call_id=tool_call_id
            )
        )

    print("ERROR: Max iter reached without final answer")
    return None