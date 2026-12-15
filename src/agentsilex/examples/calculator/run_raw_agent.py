from agentsilex import Agent, Runner, Session, tool


@tool
def calculator(expression: str) -> str:
    """Evaluate an arithmetic expression, e.g. "231 * 487 + 12", and return the result."""
    try:
        return str(eval(expression, {"__builtins__": {}}))
    except Exception:  # noqa: BLE001 - any bad expression yields N/A
        return "N/A"


calculator_agent = Agent(
    name="Calculator Assistant",
    model="ollama_chat/qwen3:0.6b-fp16",  # local Ollama serving, no API key needed
    # fp16 matters: the default Q4 quant of qwen3:0.6b almost never emits tool calls
    instructions=(
        "You are a precise calculator assistant. Never do arithmetic yourself: "
        "you MUST first call the calculator tool with the expression, then "
        "answer with the final number only."
    ),
    tools=[calculator],
    model_settings={
        "max_tokens": 4096 * 2,  # leave room for Qwen3's thinking before the answer
    },
)
# create a session, which will keep track of the dialog history
session = Session()

# few-shot priming: a tiny model like 0.6B imitates a demonstrated tool-call
# round far more reliably than it follows instructions alone
session.add_new_messages(
    [
        {"role": "user", "content": "What's 231 * 487 + 12"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_0",
                    "type": "function",
                    "function": {
                        "name": "calculator",
                        "arguments": '{"expression": "231 * 487 + 12"}',
                    },
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_0", "content": "112509"},
        {"role": "assistant", "content": "112509"},
    ]
)

# Run the agent with a user query
# 4-digit operands: too hard for 0.6B mental math, short enough to transcribe reliably
result = Runner(session).run(calculator_agent, "What's 9317 * 8642 + 517")

# output the result and the dialog history
print("Final output: ", result.final_output)
print("----")
print("Dialog history: ")
for i in session.get_dialogs():
    print(i)
