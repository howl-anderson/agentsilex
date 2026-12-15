from agentsilex import Agent, tool


@tool
def calculator(expression: str) -> str:
    """Evaluate an arithmetic expression, e.g. "231 * 487 + 12", and return the result."""
    try:
        return str(eval(expression, {"__builtins__": {}}))
    except Exception:  # noqa: BLE001 - any bad expression yields N/A
        return "N/A"


calculator_agent = Agent(
    name="Calculator Assistant",
    model=None,  # unused during RL training; set a LiteLLM model id for serving
    instructions=(
        "You are a precise calculator assistant. For any arithmetic question, "
        "first call the calculator tool with the expression, then answer with "
        "the final number only."
    ),
    tools=[calculator],
)
