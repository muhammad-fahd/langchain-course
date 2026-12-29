import inspect
import re

from dotenv import load_dotenv
from langsmith import traceable
from langsmith.wrappers import wrap_openai
from openai import OpenAI
from writing_react_prompt_tool.agent_loop import TOOLS_DICT

load_dotenv()

MAX_ITERATIONS = 5  # Maximum number of iterations for the agent loop
MODEL_NAME = "gpt-5.2-2025-12-11"  # Replace with your desired model name

client = wrap_openai(OpenAI())

# Tool descriptions are built from the functions' signatures and docstrings
TOOL_DESCRIPTIONS = "\n".join(
    f"{name}{inspect.signature(inspect.unwrap(func))}: {inspect.getdoc(func)}"
    for name, func in TOOLS_DICT.items()
)

REACT_PROMPT = """You are a helpful shopping assistant.

STRICT RULES - you must follow these exactly:
1. You must call get_product_price to get the real price.
2. Only call apply_discount AFTER you have received a price from get_product_price. Pass the exact price returned.
3. NEVER calculate discounts yourself. Always use apply_discount. If no tier is given, ask for it in your Final Answer.

You have access to these tools:

{tools}

Use exactly this format:

Question: the question you must answer
Thought: think about what to do next
Action: the tool to use, one of [{tool_names}]
Action Input: the tool arguments, comma separated, in the order of the signature
Observation: the result of the tool
... (Thought/Action/Action Input/Observation can repeat)
Thought: I now know the final answer
Final Answer: the answer to the original question

Continue from the last "Thought:" below. 

Write only the next step: never repeat the
Question or earlier steps, and never write the Observation yourself.

Question: {question}
Thought:"""


def run_tool(tool_name: str, tool_input: str):
    tool_to_use = TOOLS_DICT.get(tool_name)
    if tool_to_use is None:
        return f"Error: tool '{tool_name}' not found"

    # The model returns plain text, so split it and convert the types ourselves
    values = [
        value.split("=")[-1].strip().strip("'\"") for value in tool_input.split(",")
    ]
    parameters = inspect.signature(inspect.unwrap(tool_to_use)).parameters.values()

    try:
        args = [
            p.annotation(value) for p, value in zip(parameters, values, strict=True)
        ]
    except ValueError as error:
        return f"Error: invalid Action Input ({error})"

    return tool_to_use(*args)


@traceable(name="A ReAct prompt run", run_type="chain")
def run_agent(question: str):
    print(f"Question:: {question}")
    print("*" * 60)

    prompt = REACT_PROMPT.format(
        tools=TOOL_DESCRIPTIONS,
        tool_names=", ".join(TOOLS_DICT),
        question=question,
    )
    scratchpad = ""  # history of Thought/Action/Observation, replaces the messages list

    for iteration in range(1, MAX_ITERATIONS + 1):
        print(f"\n--------- Iteration: {iteration} ------------")

        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[{"role": "user", "content": prompt + scratchpad}],
        )
        # This model does not support the `stop` parameter, so cut the reply here
        # to discard any tool result the model invents itself
        output = response.choices[0].message.content.split("Observation:")[0].strip()
        print(output)

        final_answer = re.search(r"Final Answer:\s*(.*)", output, re.DOTALL)
        action = re.search(r"Action:\s*(\w+)\s*\nAction Input:\s*(.+)", output)

        if action:
            observation = run_tool(action.group(1), action.group(2))
        elif final_answer:
            return final_answer.group(1).strip()
        else:
            observation = (
                "Error: reply with an Action and Action Input, or a Final Answer"
            )

        print(f"Observation: {observation}")
        scratchpad += f"{output}\nObservation: {observation}\nThought:"

    print("ERROR: Max iter reached without final answer")
    return None
