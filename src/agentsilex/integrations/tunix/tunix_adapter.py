"""Adapter exposing AgentSilex agents to Tunix agentic RL training.

Tunix (https://tunix.readthedocs.io) trains LLM policies with reinforcement
learning. During training its TrajectoryCollectEngine owns the rollout loop:
the in-training model generates text, a ToolParser extracts tool calls, and a
ToolEnvironment executes them and computes rewards.

This module translates an AgentSilex Agent (instructions + @tool functions)
into the agent/environment configuration those learners expect, so the same
agent definition can be trained with Tunix and served with Runner.

Requires the `tunix` extra: pip install agentsilex[tunix]
"""

from collections.abc import Callable
from typing import Any

from tunix.rl.agentic.agents.tool_agent import ToolAgent
from tunix.rl.agentic.environments.tool_environment import ToolEnvironment
from tunix.rl.agentic.tools import base_tool

from agentsilex.agent import Agent, has_context_param
from agentsilex.function_tool import FunctionTool


def as_tunix_tool(function_tool: FunctionTool) -> type[base_tool.BaseTool]:
    """Wrap a FunctionTool into a Tunix BaseTool subclass.

    Tunix's ToolManager takes classes, not instances, and instantiates them as
    cls(name=..., description=cls.__doc__), so this returns a generated class
    whose docstring carries the tool description.
    """
    spec = function_tool.parameters_specification

    class AgentSilexTool(base_tool.BaseTool):
        def get_json_schema(self) -> dict[str, Any]:
            return {
                "type": "function",
                "function": {
                    "name": function_tool.name,
                    "description": function_tool.description,
                    "parameters": spec,
                },
            }

        def apply(self, **kwargs) -> base_tool.ToolOutput:
            # Tools that read the Runner context get an empty one during
            # training: there is no Runner in the rollout loop.
            if has_context_param(function_tool.function):
                kwargs.setdefault("context", {})
            try:
                result = function_tool(**kwargs)
            except Exception as e:  # noqa: BLE001 - surface tool failures to the model
                return base_tool.ToolOutput(name=function_tool.name, error=str(e))
            return base_tool.ToolOutput(name=function_tool.name, output=str(result))

    AgentSilexTool.__name__ = f"AgentSilexTool_{function_tool.name}"
    AgentSilexTool.__qualname__ = AgentSilexTool.__name__
    AgentSilexTool.__doc__ = function_tool.description
    return AgentSilexTool


def to_tunix(
    agent: Agent,
    *,
    reward_fn: Callable[..., float] | None = None,
    max_steps: int = 10,
    tool_parser_name: str = "qwen",
) -> dict[str, Any]:
    """Convert an AgentSilex agent into kwargs for Tunix agentic RL learners.

    Returns a dict with agent_class / agent_kwargs / env_class / env_kwargs,
    ready to be splatted into e.g. tunix's GRPOLearner:

        learner = GRPOLearner(rl_engine=..., algo_config=..., **to_tunix(agent, ...))

    Args:
        agent: The AgentSilex agent whose instructions and tools define the
            rollout behavior. Its `model` field is ignored: during training
            Tunix generates with the policy being trained.
        reward_fn: Called by the environment at episode end as
            reward_fn(task=<dataset row>, action=<final answer str>) -> float.
        max_steps: Maximum tool-use turns per episode.
        tool_parser_name: Text format tool calls are parsed from ("qwen",
            "gemini", ...); match it to the model family being trained.
    """
    if agent.handoffs.handoffs:
        raise NotImplementedError(
            "Agents with handoffs cannot be converted for Tunix RL training: "
            "multi-agent handoff has no Tunix equivalent. Train each agent "
            "separately, or expose sub-agents as tools via agent.as_tool()."
        )

    tool_map = {t.name: as_tunix_tool(t) for t in agent.tools}

    return {
        "agent_class": ToolAgent,
        "agent_kwargs": {
            "system_prompt": agent.instructions,
            "tool_map": tool_map,
            "tool_parser_name": tool_parser_name,
        },
        "env_class": ToolEnvironment,
        "env_kwargs": {
            "tool_map": tool_map,
            "reward_fn": reward_fn,
            "max_steps": max_steps,
        },
    }
