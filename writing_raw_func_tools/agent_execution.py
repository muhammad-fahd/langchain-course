import json

from dotenv import load_dotenv
from langsmith import traceable
from langsmith.wrappers import wrap_openai
from openai import OpenAI

from writing_raw_func_tools.agent_loop import TOOLS, TOOLS_DICT

load_dotenv()

MAX_ITERATIONS = 5  # Maximum number of iterations for the agent loop
MODEL_NAME = "gpt-5.2-2025-12-11"  # Replace with your desired model name

client = wrap_openai(OpenAI())  # wrap_openai keeps LLM calls visible in LangSmith


@traceable(name="A raw tool bind run", run_type="chain")
def run_agent(question: str):
    print(f"\nQuestion:: {question}")
    print("*" * 80)

    messages = [
        {
            "role": "system",
            "content": (
                "You are a helpful shopping assistant. You have access to product catalog tool and a discount tool. \n"
                "STRICT RULES - you must follow these exactly: \n"
                "1. Never guess or assume any product price. You must call get_product_price to get the real price.\n"
                "2. Only call apply_discount AFTER you have received a price from get_product_price. Pass the exact price returned by get_product_price, do NOT pass a made-up number.\n"
                "3. NEVER calculate discount yourself using math. Always use the apply_discount tool. Ask them which tier to use - do NOT assume one."
            ),
        },
        {"role": "user", "content": question},
    ]

    for iteration in range(1, MAX_ITERATIONS + 1):
        print(f"\n--------- Iteration: {iteration} ------------")

        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=messages,
            tools=TOOLS,
            parallel_tool_calls=False,  # at most one tool call per turn
        )

        ai_message = response.choices[0].message

        if not ai_message.tool_calls:
            print(f"Final answer: {ai_message.content}")
            return ai_message.content

        tool_call = ai_message.tool_calls[0]
        tool_name = tool_call.function.name
        tool_args = json.loads(
            tool_call.function.arguments
        )  # arguments arrive as a JSON string

        print(f" [Tool selected] {tool_name} with args: {tool_args}")

        tool_to_use = TOOLS_DICT.get(tool_name)

        if tool_to_use is None:
            raise ValueError(f"Tool '{tool_name}' not found")

        observation = tool_to_use(**tool_args)

        print(f"  [Tool Results]  {observation}")

        messages.append(ai_message)
        messages.append(
            {
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": str(observation),
            }
        )

    print("ERROR: Max iter reached without final answer")
    return None
