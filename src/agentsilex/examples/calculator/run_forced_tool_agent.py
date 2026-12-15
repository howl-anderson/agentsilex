"""Forced tool invocation via structured output.

A 0.6B model is erratic about *choosing* to call a tool, which muddies any
measurement of its tool-use ability. Here we remove the choice entirely:
`output_type` constrains decoding (Ollama structured outputs) so the model
MUST produce the tool arguments. The invocation rate is 100% by construction,
and the only variable left — the one worth measuring and training — is
whether the arguments are transcribed faithfully.
"""

from pydantic import BaseModel

from agentsilex import Agent, Runner, Session


def calculator(expression: str) -> str:
    """Evaluate an arithmetic expression, e.g. "231 * 487 + 12", and return the result."""
    try:
        return str(eval(expression, {"__builtins__": {}}))
    except Exception:  # noqa: BLE001 - any bad expression yields N/A
        return "N/A"


class CalculatorCall(BaseModel):
    expression: str


calculator_agent = Agent(
    name="Calculator Assistant",
    model="ollama_chat/qwen3:0.6b-fp16",
    instructions=(
        "Extract the arithmetic expression the user wants computed. "
        "Copy it exactly as written, character for character."
    ),
    output_type=CalculatorCall,  # constrained decoding: the model MUST emit {"expression": ...}
)

QUERY = "What's 9317 * 8642 + 517"
EXPECTED_EXPRESSION = "9317 * 8642 + 517"
TRIALS = 10

exact = 0
for i in range(TRIALS):
    call = Runner(Session()).run(calculator_agent, QUERY).final_output
    ok = call.expression == EXPECTED_EXPRESSION
    exact += ok
    print(f"trial {i}: {'OK  ' if ok else 'DIFF'} expression={call.expression!r} -> {calculator(call.expression)}")

print("----")
print(f"Invocation rate: {TRIALS}/{TRIALS} (forced by constrained decoding)")
print(f"Transcription accuracy: {exact}/{TRIALS}")
