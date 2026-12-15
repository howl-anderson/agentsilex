"""Minimal agentic RL demo: teach Qwen3-0.6B to use a calculator tool.

Each question is `a * b + c` with 5-digit operands. The 9-10 digit answer is
beyond what a 0.6B model can compute in its head, so the only way to earn
reward is to call the calculator tool and copy its result.

How one episode runs (all inside tunix, driven by the learner):
  1. ToolEnvironment.reset() returns the dataset row; ToolAgent turns it into
     [system: instructions + tool schema, user: question].
  2. The policy generates text. QwenToolParser looks for
     <tool_call>{"name": ..., "arguments": {...}}</tool_call>.
  3. If found, ToolEnvironment runs the agentsilex @tool and feeds the result
     back as a "tool" message; the model generates again.
  4. A reply without a tool call is the final answer: the environment calls
     calculator_reward(task=row, action=reply) and the episode ends.

How GRPO learns from it: every question is rolled out NUM_GENERATIONS times.
Advantage = (reward - group mean) / group std, so only groups whose samples
got different rewards produce a gradient.
"""

import random
import re

import grain
import jax
from jax import numpy as jnp
from jax.experimental import mesh_utils
import numpy as np
import optax
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer

from tunix.generate import sampler as sampler_lib
from tunix.models.qwen3 import model as model_lib
from tunix.models.qwen3 import params as params_lib
from tunix.rl import rl_cluster as rl_engine_lib
from tunix.rl.agentic import agentic_grpo_learner
from tunix.rl.agentic.parser.chat_template_parser import parser
from tunix.rl.rollout import base_rollout

from agentsilex.examples.calculator.agent import calculator_agent
from agentsilex.integrations.tunix.tunix_adapter import to_tunix

MODEL_VERSION = "Qwen/Qwen3-0.6B"
MODEL_DOWNLOAD_DIR = "/tmp/models/Qwen3-0.6B"

BATCH_SIZE = 8  # questions per training step
NUM_GENERATIONS = 4  # GRPO group size: rollouts per question
NUM_BATCHES = 30  # training steps
EVAL_ROWS = 64  # held-out questions, never trained on
MAX_PROMPT_LENGTH = 768  # system prompt incl. tool schema + question
MAX_RESPONSE_LENGTH = 512  # whole episode: tool call + tool result + answer

# ----------------------------------------------------------------------------
# Sampling seed fix.
# RolloutConfig.seed defaults to None, and tunix's Sampler turns None into
# PRNGKey(0) on EVERY call. The agentic learner samples each episode in its own
# call, so all NUM_GENERATIONS rollouts of a question would be token-identical:
# every group has zero reward variance, every advantage is 0, nothing is
# learned. Give each call a fresh seed instead.
# ----------------------------------------------------------------------------
_original_sampler_call = sampler_lib.Sampler.__call__
_sampler_calls = [0]


def _fresh_seed_sampler_call(self, *args, **kwargs):
    if kwargs.get("seed") is None:
        _sampler_calls[0] += 1
        kwargs["seed"] = _sampler_calls[0]
    return _original_sampler_call(self, *args, **kwargs)


sampler_lib.Sampler.__call__ = _fresh_seed_sampler_call

# ----------------------------------------------------------------------------
# Dataset: one dict per episode, string fields only.
# "question" becomes the user message (ToolAgent), "answer" is read by the
# reward, and the learner requires a "prompts" key to exist (its value is
# unused by ToolAgent).
# ----------------------------------------------------------------------------


def make_rows(num_rows: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    rows = []
    for _ in range(num_rows):
        a, b, c = (rng.randint(10_000, 99_999) for _ in range(3))
        rows.append({
            "prompts": "",
            "question": f"What is {a} * {b} + {c}?",
            "answer": str(a * b + c),
        })
    return rows


def calculator_reward(task, action) -> float:
    """Episode reward: 1.0 iff the last integer in the final answer is exact."""
    # The learner splits each batch back into single rows with np.array, so
    # every task field is a 1-element array here, not a str.
    answer = str(np.asarray(task["answer"]).item())
    numbers = re.findall(r"-?\d+", str(action).replace(",", ""))
    return 1.0 if numbers and numbers[-1] == answer else 0.0


# ----------------------------------------------------------------------------
# Model: Qwen3-0.6B actor (trained) + frozen reference (for the KL penalty).
# ----------------------------------------------------------------------------
snapshot_download(MODEL_VERSION, local_dir=MODEL_DOWNLOAD_DIR)

mesh = jax.sharding.Mesh(
    mesh_utils.create_device_mesh((1, jax.device_count())), ("fsdp", "tp")
)
config = model_lib.ModelConfig.qwen3_0p6b()
actor = params_lib.create_model_from_safe_tensors(
    MODEL_DOWNLOAD_DIR, config, mesh, dtype=jnp.bfloat16
)
reference = params_lib.create_model_from_safe_tensors(
    MODEL_DOWNLOAD_DIR, config, mesh, dtype=jnp.bfloat16
)

tokenizer = AutoTokenizer.from_pretrained(MODEL_VERSION)

# ----------------------------------------------------------------------------
# Tunix wiring: cluster -> engine -> GRPO learner.
# Actor and rollout share one mesh, so they share one model object: weights
# updated by training are used by the next rollout without any sync.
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
        eval_every_n_steps=5,  # held-out eval at steps 0, 5, 10, ...
        max_steps=NUM_BATCHES,
        # Batch sizes count questions, not episodes. One optimizer update
        # covers mini_batch_size questions, computed train_micro_batch_size
        # at a time: tunix derives gradient accumulation steps as 8 // 2 = 4.
        mini_batch_size=BATCH_SIZE,
        train_micro_batch_size=2,
        # Must equal train_micro_batch_size (tunix raises otherwise).
        compute_logps_micro_batch_size=2,
    ),
    rollout_config=base_rollout.RolloutConfig(
        max_prompt_length=MAX_PROMPT_LENGTH,
        # Must equal GRPOConfig.max_response_length (tunix raises otherwise).
        max_tokens_to_generate=MAX_RESPONSE_LENGTH,
        kv_cache_size=MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH + 256,
        temperature=0.7,
        # The sampler's logprobs are used as GRPO's old logprobs.
        return_logprobs=True,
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
        # An episode still calling tools at step 3 is cut off with reward 0;
        # calculator_reward is never called for it.
        max_steps=3,
        tool_parser_name="qwen",
    ),
)

if __name__ == "__main__":
    rows = make_rows(EVAL_ROWS + BATCH_SIZE * NUM_BATCHES, seed=0)
    trainer.train(
        train_dataset=grain.MapDataset.source(rows[EVAL_ROWS:]).batch(BATCH_SIZE),
        eval_dataset=grain.MapDataset.source(rows[:EVAL_ROWS]).batch(BATCH_SIZE),
    )
