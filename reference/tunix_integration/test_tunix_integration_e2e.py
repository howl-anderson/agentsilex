"""End-to-end test for the Tunix agentic RL integration.

This test defines the contract of `agentsilex.integrations.tunix.to_tunix`:
an AgentSilex agent (instructions + @tool functions) is converted into the
agent/environment configuration that Tunix's agentic RL learners consume, and
a full rollout episode is collected with Tunix's REAL TrajectoryCollectEngine.

The in-training model is replaced by a scripted `model_call` that returns
canned Qwen-format tool-call text, so the test exercises the whole rollout
pipeline (system prompt with tool schemas -> tool-call parsing -> AgentSilex
tool execution -> reward computation -> trajectory) without JAX models or
accelerators.

Requires `google-tunix` to be installed; skipped otherwise.
"""

import asyncio

import pytest

tunix = pytest.importorskip("tunix")

import numpy as np  # noqa: E402
from tunix.rl.agentic.agents import agent_types  # noqa: E402
from tunix.rl.agentic.trajectory.trajectory_collect_engine import (  # noqa: E402
    TrajectoryCollectEngine,
)
from tunix.rl.rollout import base_rollout  # noqa: E402

from agentsilex import Agent, tool  # noqa: E402
from agentsilex.integrations.tunix import to_tunix  # noqa: E402


# ---------------------------------------------------------------------------
# The agent under training: a plain AgentSilex definition, nothing special.
# ---------------------------------------------------------------------------

weather_tool_calls = []


@tool
def get_weather(city: str) -> str:
    """Get weather information for a city."""
    weather_tool_calls.append(city)
    return "SUNNY"


def make_agent() -> Agent:
    return Agent(
        name="Weather Assistant",
        model="unused-during-training",
        instructions="Help users find weather information using the available tools.",
        tools=[get_weather],
    )


# ---------------------------------------------------------------------------
# Scripted policy: stands in for the JAX model that Tunix would be training.
# Turn 1 calls the weather tool in Qwen text format; turn 2 answers in plain
# text, which Tunix's ToolAgent treats as the terminal finish(response=...).
# ---------------------------------------------------------------------------

SCRIPTED_RESPONSES = [
    'Let me look that up.\n<tool_call>{"name": "get_weather",'
    ' "arguments": {"city": "Monte Cristo"}}</tool_call>',
    "The weather in Monte Cristo is SUNNY.",
]


def make_scripted_model_call():
    turn = {"i": 0}

    def model_call(chat_completions, env, max_generation_steps=None, **kwargs):
        text = SCRIPTED_RESPONSES[turn["i"]]
        turn["i"] += 1
        return base_rollout.RolloutOutput(
            text=[text],
            logits=None,
            tokens=[np.array([0], dtype=np.int32)],
            left_padded_prompt_tokens=None,
            logprobs=None,
        )

    return model_call


# ---------------------------------------------------------------------------
# Reward: episode-final, called by the environment as reward_fn(task, action)
# where `action` is the agent's final answer string.
# ---------------------------------------------------------------------------


def weather_reward(task, action) -> float:
    return 1.0 if "sunny" in action.lower() else 0.0


# ---------------------------------------------------------------------------
# The end-to-end rollout episode.
# ---------------------------------------------------------------------------


def test_full_rollout_episode_with_tunix_engine():
    weather_tool_calls.clear()

    cfg = to_tunix(
        make_agent(),
        reward_fn=weather_reward,
        max_steps=4,
        tool_parser_name="qwen",
    )

    # to_tunix returns exactly the kwargs Tunix learners accept.
    assert set(cfg) == {"agent_class", "agent_kwargs", "env_class", "env_kwargs"}

    # Instantiate agent and env the same way AgenticRLLearner does
    # (agentic_rl_learner.AgenticRLLearner._create_agent_env_pair).
    rollout_agent = cfg["agent_class"](**cfg["agent_kwargs"])
    task = {"question": "What's the weather in Monte Cristo?"}
    env = cfg["env_class"](task, group_id=0, pair_index=0, **cfg["env_kwargs"])

    engine = TrajectoryCollectEngine(
        rollout_agent,
        env,
        model_call=make_scripted_model_call(),
    )
    trajectory = asyncio.run(engine.collect(mode="Trajectory"))

    # The AgentSilex @tool function was executed by Tunix's environment.
    assert weather_tool_calls == ["Monte Cristo"]

    # Turn 1: tool call step, its observation carries the tool output.
    # Turn 2: finish step, terminal, rewarded.
    assert len(trajectory.steps) == 2
    assert "SUNNY" in str(trajectory.steps[0].observation)
    assert trajectory.steps[1].done
    assert trajectory.status == agent_types.TrajectoryStatus.SUCCEEDED
    assert trajectory.reward == 1.0

    # The conversation history follows the standard shape: the tool result
    # went back to the model as a role="tool" message.
    roles = [m["role"] for m in rollout_agent.chat_completions]
    assert roles == ["system", "user", "assistant", "tool", "assistant"]


def test_tool_schema_is_exposed_to_the_model():
    cfg = to_tunix(make_agent(), reward_fn=weather_reward, max_steps=4)

    rollout_agent = cfg["agent_class"](**cfg["agent_kwargs"])

    # The system prompt must contain the agent's instructions and the JSON
    # schema of its tools, so the in-training model learns to call them.
    system_msg = rollout_agent.chat_completions[0]
    assert system_msg["role"] == "system"
    assert "Help users find weather information" in system_msg["content"]
    assert "get_weather" in system_msg["content"]
    assert "city" in system_msg["content"]
