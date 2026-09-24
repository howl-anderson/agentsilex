"""Minimal agentic RL demo: teach Qwen3-0.6B to use a calculator tool.

The task is multi-digit arithmetic: the 0.6B model cannot do it in its head,
but solves it perfectly by calling the calculator tool. Reward is 1.0 iff the
final number matches. Expected learning curve: tool-call format converges in
the first ~20 steps, answer accuracy climbs afterwards (watch
`trajectory_rewards/mean` in the logs).

Made to run on a single TPU host (e.g. a free Kaggle TPU session) in a few
hours. Everything not essential is left at tunix defaults.
"""

import os
import random
import re

import grain
import jax
from jax import numpy as jnp
from jax.experimental import mesh_utils
import optax
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer

from tunix.models.qwen3 import model as model_lib
from tunix.models.qwen3 import params as params_lib
from tunix.rl import rl_cluster as rl_engine_lib
from tunix.rl.agentic import agentic_grpo_learner
from tunix.rl.agentic.parser.chat_template_parser import parser
from tunix.rl.rollout import base_rollout

from agentsilex.examples.calculator.agent import calculator_agent
from agentsilex.integrations.tunix.tunix_adapter import to_tunix

# ----------------------------------------------------------------------------
# The only knobs. Everything else stays at tunix defaults.
# Each knob can be overridden via an env var of the same name, e.g. a small
# local CPU smoke run: BATCH_SIZE=2 NUM_GENERATIONS=2 MAX_RESPONSE_LENGTH=256
# ----------------------------------------------------------------------------
MODEL_VERSION = "Qwen/Qwen3-0.6B"
MODEL_DOWNLOAD_DIR = "/tmp/models/Qwen3-0.6B"

_knob = lambda name, default: int(os.environ.get(name, default))
BATCH_SIZE = _knob("BATCH_SIZE", 8)  # prompts per training step
NUM_GENERATIONS = _knob("NUM_GENERATIONS", 4)  # GRPO group size (samples per prompt)
NUM_BATCHES = _knob("NUM_BATCHES", 50)  # training steps
MAX_PROMPT_LENGTH = _knob("MAX_PROMPT_LENGTH", 768)  # system prompt incl. tool schema + question
MAX_RESPONSE_LENGTH = _knob("MAX_RESPONSE_LENGTH", 512)  # whole episode: tool call + final answer

# ----------------------------------------------------------------------------
# Dataset: synthetic multi-digit arithmetic, one dict per episode.
# "question" becomes the user message (ToolAgent), "answer" is read by the
# reward below, and the learner requires a "prompts" key to exist.
# ----------------------------------------------------------------------------


def make_dataset(num_rows: int, seed: int) -> grain.MapDataset:
    rng = random.Random(seed)
    rows = []
    for _ in range(num_rows):
        a, b, c = rng.randint(100, 999), rng.randint(100, 999), rng.randint(10, 99)
        rows.append({
            "prompts": "",
            "question": f"What is {a} * {b} + {c}?",
            "answer": str(a * b + c),
        })
    return grain.MapDataset.source(rows).batch(BATCH_SIZE)


def calculator_reward(task, action) -> float:
    """Episode reward: the last number in the final answer matches exactly."""
    numbers = re.findall(r"-?\d+", str(action).replace(",", ""))
    if numbers and numbers[-1] == task["answer"]:
        return 1.0
    return 0.2 if numbers else 0.0  # partial credit keeps GRPO groups non-degenerate


# ----------------------------------------------------------------------------
# Model: Qwen3-0.6B actor (trained) + frozen reference, on one mesh.
# ----------------------------------------------------------------------------
if not os.path.isdir(MODEL_DOWNLOAD_DIR):
    snapshot_download(MODEL_VERSION, local_dir=MODEL_DOWNLOAD_DIR)

mesh = jax.sharding.Mesh(
    mesh_utils.create_device_mesh((1, jax.device_count())), ("fsdp", "tp")
)
config = model_lib.ModelConfig.qwen3_0p6b()
actor = params_lib.create_model_from_safe_tensors(
    MODEL_DOWNLOAD_DIR, config, mesh, dtype=jnp.bfloat16  # fp32 overflows v3-8 HBM
)
reference = params_lib.create_model_from_safe_tensors(
    MODEL_DOWNLOAD_DIR, config, mesh, dtype=jnp.bfloat16
)

tokenizer = AutoTokenizer.from_pretrained(MODEL_VERSION)

# ----------------------------------------------------------------------------
# Tunix wiring: cluster -> engine -> GRPO learner.
# ----------------------------------------------------------------------------
cluster_config = rl_engine_lib.ClusterConfig(
    role_to_mesh={
        rl_engine_lib.Role.ACTOR: mesh,
        rl_engine_lib.Role.REFERENCE: mesh,
        rl_engine_lib.Role.ROLLOUT: mesh,
    },
    rollout_engine="vanilla",
    training_config=rl_engine_lib.RLTrainingConfig(
        actor_optimizer=optax.adamw(learning_rate=1e-6),
        eval_every_n_steps=1_000_000,  # no eval dataset; effectively off
        max_steps=NUM_BATCHES,
        # Batch sizes are in prompts. Micro batch sizes must divide BATCH_SIZE,
        # and compute_logps_micro_batch_size must equal train_micro_batch_size.
        mini_batch_size=BATCH_SIZE,
        train_micro_batch_size=min(2, BATCH_SIZE),
        # Generate in chunks: the vanilla sampler's KV cache for all
        # BATCH_SIZE*NUM_GENERATIONS sequences at once overflows v3-8 HBM.
        rollout_micro_batch_size=min(8, BATCH_SIZE * NUM_GENERATIONS),
        compute_logps_micro_batch_size=min(2, BATCH_SIZE),
    ),
    rollout_config=base_rollout.RolloutConfig(
        max_prompt_length=MAX_PROMPT_LENGTH,
        max_tokens_to_generate=MAX_RESPONSE_LENGTH,
        kv_cache_size=MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH + 256,
        temperature=0.7,
        return_logprobs=True,  # required by the agentic learner
    ),
)

rl_engine = rl_engine_lib.RLEngine(
    actor=actor,
    reference=reference,
    tokenizer=tokenizer,
    cluster_config=cluster_config,
)

grpo_config = agentic_grpo_learner.GRPOConfig(
    num_generations=NUM_GENERATIONS,
    max_response_length=MAX_RESPONSE_LENGTH,
)

# The agentsilex agent plugs in here: its instructions + tools become the
# rollout ToolAgent/ToolEnvironment, and calculator_reward scores episodes.
# With no learner-level reward_fns, these episode rewards drive GRPO directly.
trainer = agentic_grpo_learner.GRPOLearner(
    rl_engine=rl_engine,
    algo_config=grpo_config,
    chat_parser=parser.QwenChatTemplateParser(tokenizer, enable_thinking=False),
    **to_tunix(
        calculator_agent,
        reward_fn=calculator_reward,
        max_steps=3,
        tool_parser_name="qwen",
    ),
)

if __name__ == "__main__":
    trainer.train(train_dataset=make_dataset(BATCH_SIZE * NUM_BATCHES, seed=0))
