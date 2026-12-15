from typing import Any

from pydantic import BaseModel, ConfigDict

from agentsilex.agent import Agent


class RunResult(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    final_output: Any
    function_calls: list[tuple[str, str, Any]]
    last_agent: Agent
