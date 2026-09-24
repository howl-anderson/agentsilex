"""End-to-end lifecycle of training an AgentSilex agent with Tunix agentic RL.

This demo is the "north star" for the Tunix integration: define an agent once
with AgentSilex, train its policy with reinforcement learning via Tunix (GRPO),
then serve the trained model and run the very same agent definition in
production with Runner.

The three phases:

    Phase 1 (anywhere):        define the agent with @tool + Agent
    Phase 2 (TPU/GPU machine): convert with to_tunix() and train with Tunix
    Phase 3 (anywhere):        serve the trained checkpoint (e.g. vLLM) and
                               run the same agent with Runner via LiteLLM

Phase 2 requires `pip install agentsilex[tunix]` (which pulls in google-tunix
and JAX) and accelerator hardware. Phases 1 and 3 only need agentsilex.
"""

# =============================================================================
# Phase 1: Define the agent ONCE — shared by training and production
# =============================================================================

from agentsilex import Agent, Runner, Session, tool


@tool
def get_weather(city: str) -> str:
    """Get weather information for a city."""
    return "SUNNY"


weather_agent = Agent(
    name="Weather Assistant",
    # The model field is used by Runner in production (Phase 3).
    # During RL training (Phase 2) Tunix owns the model: it generates with the
    # policy being trained, so this field is ignored there.
    model="hosted_vllm/qwen3-4b-weather",
    instructions="Help users find weather information using the available tools.",
    tools=[get_weather],
)


# =============================================================================
# Phase 2: Train the agent's policy with Tunix GRPO
# =============================================================================
#
# Everything below follows the structure of Tunix's own agentic training
# scripts (see tunix/examples/math_gsm8k/qwen_agentic_maxtext.py). The only
# AgentSilex-specific part is `to_tunix(...)`: it converts the agent's
# instructions and @tool functions into the agent_class/agent_kwargs and
# env_class/env_kwargs that Tunix's GRPOLearner expects. Tunix then drives the
# rollout loop itself (TrajectoryCollectEngine): the in-training model emits
# text, a ToolParser extracts tool calls, and your @tool functions are executed
# by the ToolEnvironment to produce observations and rewards.


def train():
    import grain
    from tunix.rl import rl_cluster as rl_engine_lib
    from tunix.rl.agentic import agentic_grpo_learner

    from agentsilex.integrations.tunix import to_tunix

    # -- Reward: called by the environment when the episode finishes.
    # `task` is one dataset row; `action` is the agent's final answer string.
    def weather_reward(task, action) -> float:
        return 1.0 if task["expected"].lower() in action.lower() else 0.0

    # -- Dataset: each row becomes the initial observation of one episode.
    # The "question" key is turned into the user message by Tunix's ToolAgent.
    rows = [
        {"question": "What's the weather in Monte Cristo?", "expected": "sunny"},
        {"question": "Is it raining in Atlantis right now?", "expected": "sunny"},
        # ... in practice, hundreds of task rows
    ]
    train_dataset = grain.MapDataset.source(rows).batch(4)

    # -- The AgentSilex → Tunix bridge. This is the integration's core API:
    # it returns kwargs for GRPOLearner so that rollouts use this agent's
    # system prompt and tools.
    #   * tool_parser_name selects the text format tool calls are parsed from
    #     ("qwen", "gemini", ...) — match it to the model family you train.
    #   * max_steps bounds tool-use turns per episode.
    tunix_agent_cfg = to_tunix(
        weather_agent,
        reward_fn=weather_reward,
        max_steps=4,
        tool_parser_name="qwen",
    )

    # -- Standard Tunix boilerplate: load actor/reference models, build meshes,
    # optimizer and cluster config. This is independent of AgentSilex; copy it
    # from a Tunix example for your model and hardware.
    rl_engine = rl_engine_lib.RLEngine(
        actor=...,  # e.g. Qwen3-4B flax model
        reference=...,
        tokenizer=...,
        cluster_config=...,  # meshes, RLTrainingConfig, rollout (vLLM) config
    )

    grpo_config = agentic_grpo_learner.GRPOConfig(
        num_generations=8,  # trajectories sampled per task row (GRPO group)
        num_iterations=1,
        beta=0.08,
        epsilon=0.2,
        max_concurrency=16,  # parallel rollout episodes
        max_response_length=2048,
    )

    learner = agentic_grpo_learner.GRPOLearner(
        rl_engine=rl_engine,
        algo_config=grpo_config,
        chat_parser=...,  # chat template parser matching the tokenizer
        **tunix_agent_cfg,  # agent_class / agent_kwargs / env_class / env_kwargs
    )

    learner.train(train_dataset=train_dataset)
    # Checkpoints land in cluster_config.training_config.checkpoint_root_directory.


# =============================================================================
# Phase 3: Serve the trained model and run the SAME agent in production
# =============================================================================
#
# Export the trained checkpoint to safetensors and serve it with any
# OpenAI-compatible server, e.g.:
#
#     vllm serve ./trained-weather-model --served-model-name qwen3-4b-weather
#
# Then the untouched Phase 1 agent definition runs against it via LiteLLM:


def main():
    session = Session()
    runner = Runner(session)
    result = runner.run(weather_agent, "What's the weather in Monte Cristo?")
    print(result.final_output)


if __name__ == "__main__":
    main()
