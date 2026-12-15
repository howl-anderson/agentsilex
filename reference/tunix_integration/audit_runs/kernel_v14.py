"""Agentic RL demo: teach Qwen3-0.6B to call a calculator tool, with Tunix GRPO.

The agent is defined with AgentSilex (https://github.com/howl-anderson/agentsilex)
and trained with Tunix (https://github.com/google/tunix). Runs on a Kaggle
TPU v5e-8 or on a CUDA GPU.

Task: answer "What is a * b + c?" where a, b, c are random 5-digit integers.
The answers are 9-10 digit integers, which a 0.6B model cannot compute in its
head, so a correct answer has to come from the calculator tool.

Reward: 1.0 if the last integer in the final answer equals the true value
exactly, otherwise 0.0. No partial credit.

Evaluation: 64 held-out questions (never trained on), 4 samples each, at
step 0 (untrained model) and every 5 steps after that.

Audit: everything is logged to AUDIT_DIR (default /kaggle/working/audit) as JSONL:
  - training_data.jsonl     every dataset row, with its split (train / eval)
  - tool_invocations.jsonl  every calculator call (expression, result)
  - episodes.jsonl          every episode (question, expected, final action, reward)
  - rollouts.jsonl          every environment step of every rollout
  - summary.json            the post-run audit computed at the end
The post-run audit checks that every rewarded episode's exact answer appears
in a logged calculator result (so the reward can only come through the tool),
and that the samples of a GRPO group are not all identical (see the seed note
below).

Settings can be overridden with environment variables: NUM_BATCHES,
BATCH_SIZE, NUM_GENERATIONS, MAX_PROMPT_LENGTH, MAX_RESPONSE_LENGTH,
TRAIN_MICRO_BATCH, EVAL_ROWS, EVAL_EVERY, DATASET_SEED, AUDIT_DIR.

Full write-up with all runs and numbers:
https://github.com/howl-anderson/agentsilex/blob/main/reference/tunix_integration/audit_runs/REPORT.md
"""

import importlib.util
import subprocess
import sys

# Kaggle: install deps. A prepared env (uv project next to this dir) already
# has them, and uv venvs have no pip. Tunix is pinned to the commit this
# script was verified against.
if importlib.util.find_spec("tunix") is None:
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "--no-deps",
         "git+https://github.com/google/tunix.git@0a9211eaf13723ecd2b61f6475a40ff2e49df3d3"],
        check=True,
    )
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q",
         "agentsilex", "google-metrax", "perfetto", "grain", "qwix",
         "flax", "optax", "jaxtyping", "sentencepiece", "safetensors"],
        check=True,
    )

import json
import os
import random
import re
from typing import Any, Callable, Dict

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
from tunix.rl.agentic.agents.tool_agent import ToolAgent
from tunix.rl.agentic.environments.tool_environment import ToolEnvironment
from tunix.rl.agentic.parser.chat_template_parser import parser
from tunix.rl.agentic.tools import base_tool
from tunix.rl.rollout import base_rollout
from tunix.generate import sampler as sampler_lib

# RolloutConfig.seed defaults to None, which the Sampler turns into
# PRNGKey(0) on EVERY call. Agentic rollouts sample each episode in its own
# call, so all NUM_GENERATIONS samples of a prompt come out token-identical
# -> every GRPO advantage is 0 -> no learning (google/tunix#2398).
# Give every call a fresh seed.
_orig_sampler_call = sampler_lib.Sampler.__call__
_sampler_calls = [0]


def _fresh_seed_sampler_call(self, *args, **kwargs):
    if kwargs.get("seed") is None:
        _sampler_calls[0] += 1
        kwargs["seed"] = _sampler_calls[0]
    return _orig_sampler_call(self, *args, **kwargs)


sampler_lib.Sampler.__call__ = _fresh_seed_sampler_call

from agentsilex import Agent, tool
from agentsilex.agent import has_context_param
from agentsilex.function_tool import FunctionTool

print("jax devices:", jax.devices(), flush=True)

AUDIT_DIR = os.environ.get("AUDIT_DIR", "/kaggle/working/audit")
os.makedirs(AUDIT_DIR, exist_ok=True)


def audit_log(filename: str, record: dict) -> None:
    # grain batching turns dataset fields into numpy types; make them JSON-safe
    to_py = lambda o: o.item() if hasattr(o, "item") else str(o)
    with open(os.path.join(AUDIT_DIR, filename), "a") as f:
        f.write(json.dumps(record, ensure_ascii=False, default=to_py) + "\n")


# ----------------------------------------------------------------------------
# agentsilex -> tunix adapter (inlined copy of integrations/tunix)
# ----------------------------------------------------------------------------


def as_tunix_tool(function_tool: FunctionTool) -> type[base_tool.BaseTool]:
    spec = function_tool.parameters_specification

    class AgentSilexTool(base_tool.BaseTool):
        def get_json_schema(self) -> Dict[str, Any]:
            return {
                "type": "function",
                "function": {
                    "name": function_tool.name,
                    "description": function_tool.description,
                    "parameters": spec,
                },
            }

        def apply(self, **kwargs) -> base_tool.ToolOutput:
            if has_context_param(function_tool.function):
                kwargs.setdefault("context", {})
            try:
                result = function_tool(**kwargs)
            except Exception as e:
                return base_tool.ToolOutput(name=function_tool.name, error=str(e))
            return base_tool.ToolOutput(name=function_tool.name, output=str(result))

    AgentSilexTool.__name__ = f"AgentSilexTool_{function_tool.name}"
    AgentSilexTool.__doc__ = function_tool.description
    return AgentSilexTool


def to_tunix(
    agent: Agent,
    *,
    reward_fn: Callable[..., float] | None = None,
    max_steps: int = 10,
    tool_parser_name: str = "qwen",
) -> Dict[str, Any]:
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


# ----------------------------------------------------------------------------
# The agent, with an audit trail on the tool
# ----------------------------------------------------------------------------

_tool_log_seq = [0]


@tool
def calculator(expression: str) -> str:
    """Evaluate an arithmetic expression, e.g. "231 * 487 + 12", and return the result."""
    try:
        result = str(eval(expression, {"__builtins__": {}}))
    except Exception:
        result = "N/A"
    _tool_log_seq[0] += 1
    audit_log("tool_invocations.jsonl", {
        "seq": _tool_log_seq[0],
        "expression": str(expression),
        "result": result,
    })
    return result


class LoggingToolEnvironment(ToolEnvironment):
    """ToolEnvironment that logs every step of every rollout for audit/review.

    The learner passes group_id (one per prompt) and pair_index (which of the
    NUM_GENERATIONS samples) via **kwargs; BaseTaskEnv keeps them in
    self.extra_kwargs, giving each record exact episode attribution.
    """

    def _step_impl(self, action):
        result = super()._step_impl(action)
        audit_log("rollouts.jsonl", {
            "group_id": str(self.extra_kwargs.get("group_id")),
            "pair_index": self.extra_kwargs.get("pair_index"),
            "step": self.step_count,
            "question": _scalar(self.task["question"]) if self.task else "",
            "action": str(action)[:2000],
            "observation": str(result.observation)[:1000],
            "done": bool(result.done),
            "reward": float(result.reward),
        })
        return result


calculator_agent = Agent(
    name="Calculator Assistant",
    model=None,
    instructions=(
        "You are a precise calculator assistant. For any arithmetic question, "
        "first call the calculator tool with the expression, then answer with "
        "the final number only."
    ),
    tools=[calculator],
)

# ----------------------------------------------------------------------------
# Knobs
# ----------------------------------------------------------------------------
MODEL_VERSION = "Qwen/Qwen3-0.6B"
MODEL_DOWNLOAD_DIR = "/tmp/models/Qwen3-0.6B"

_knob = lambda name, default: int(os.environ.get(name, default))
BATCH_SIZE = _knob("BATCH_SIZE", 8)
NUM_GENERATIONS = _knob("NUM_GENERATIONS", 4)
NUM_BATCHES = _knob("NUM_BATCHES", 16)  # converges by step ~10; 16 so the step-15 eval runs
MAX_PROMPT_LENGTH = _knob("MAX_PROMPT_LENGTH", 256)  # rendered prompt is 245 tokens
MAX_RESPONSE_LENGTH = _knob("MAX_RESPONSE_LENGTH", 256)  # longest model output seen: 142 tokens
DATASET_SEED = _knob("DATASET_SEED", 20260921)
EVAL_ROWS = _knob("EVAL_ROWS", 64)  # held-out prompts, never trained on
EVAL_EVERY = _knob("EVAL_EVERY", 5)  # evaluated at step 0, 5, 10, ...

# Single tier: 5-digit operands, 9-10 digit answers - beyond 0.6B mental math.
# (With 4-digit operands the untrained model is already right 97% of the
# time, so those questions carry no learning signal.)
TIERS = [(5, 1.0)]


def make_rows(num_rows: int, seed: int) -> list:
    rng = random.Random(seed)
    rows, seen_expr, seen_ans = [], set(), set()
    while len(rows) < num_rows:
        digits = rng.choices([t[0] for t in TIERS], weights=[t[1] for t in TIERS])[0]
        lo, hi = 10 ** (digits - 1), 10 ** digits - 1
        a, b = rng.randint(lo, hi), rng.randint(lo, hi)
        c = rng.randint(lo, hi)
        expression = f"{a} * {b} + {c}"
        answer = str(a * b + c)
        if expression in seen_expr or answer in seen_ans:
            continue
        seen_expr.add(expression)
        seen_ans.add(answer)
        # string fields only: grain batching turns non-string fields into
        # arrays that crash tunix's per-sample task handling
        rows.append({
            "prompts": "",
            "question": f"What is {expression}?",
            "expression": expression,
            "answer": answer,
        })
    return rows


_ALL_ROWS = make_rows(EVAL_ROWS + BATCH_SIZE * NUM_BATCHES, seed=DATASET_SEED)
EVAL_ROWS_DATA = [{**r, "split": "eval"} for r in _ALL_ROWS[:EVAL_ROWS]]
ROWS = [{**r, "split": "train"} for r in _ALL_ROWS[EVAL_ROWS:]]
for row in EVAL_ROWS_DATA + ROWS:
    audit_log("training_data.jsonl", row)
print(f"[data] {len(ROWS)} train + {len(EVAL_ROWS_DATA)} held-out eval rows written to audit/training_data.jsonl", flush=True)

_episode_seq = [0]
_rewards: list = []
_eval_rewards: list = []
EVAL_EPISODES_PER_ROUND = EVAL_ROWS * NUM_GENERATIONS


def _scalar(value) -> str:
    # task fields arrive as 1-element numpy arrays (grain batching);
    # str(array) gives "['123']", which never matches any answer
    if hasattr(value, "tolist"):
        value = value.tolist()
    while isinstance(value, (list, tuple)) and value:
        value = value[0]
    return str(value)


def calculator_reward(task, action) -> float:
    expected = _scalar(task["answer"])
    numbers = re.findall(r"-?\d+", str(action).replace(",", ""))
    r = 1.0 if numbers and numbers[-1] == expected else 0.0
    split = _scalar(task["split"])
    _episode_seq[0] += 1
    record = {"seq": _episode_seq[0], "split": split}
    if split == "eval":
        _eval_rewards.append(r)
        eval_round = (len(_eval_rewards) - 1) // EVAL_EPISODES_PER_ROUND
        record["eval_round"] = eval_round
        record["eval_step"] = eval_round * EVAL_EVERY
        if len(_eval_rewards) % EVAL_EPISODES_PER_ROUND == 0:
            done = _eval_rewards[-EVAL_EPISODES_PER_ROUND:]
            print(f"[eval] step={eval_round * EVAL_EVERY} held-out accuracy="
                  f"{sum(done) / len(done):.3f} ({len(done)} episodes)", flush=True)
    else:
        _rewards.append(r)
    audit_log("episodes.jsonl", {
        **record,
        "question": _scalar(task["question"]),
        "expected": expected,
        "expression": _scalar(task["expression"]),
        "action": str(action)[:2000],
        "reward": r,
    })
    if split != "eval" and len(_rewards) % (BATCH_SIZE * NUM_GENERATIONS) == 0:
        recent = _rewards[-BATCH_SIZE * NUM_GENERATIONS * 4:]
        print(
            f"[reward] episodes={len(_rewards)}"
            f" mean(recent)={sum(recent) / len(recent):.3f}"
            f" mean(all)={sum(_rewards) / len(_rewards):.3f}",
            flush=True,
        )
    return r


# ----------------------------------------------------------------------------
# Model + trainer
# ----------------------------------------------------------------------------

if not os.path.isdir(MODEL_DOWNLOAD_DIR):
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

cluster_config = rl_engine_lib.ClusterConfig(
    role_to_mesh={
        rl_engine_lib.Role.ACTOR: mesh,
        rl_engine_lib.Role.REFERENCE: mesh,
        rl_engine_lib.Role.ROLLOUT: mesh,
    },
    rollout_engine="vanilla",
    training_config=rl_engine_lib.RLTrainingConfig(
        actor_optimizer=optax.adamw(learning_rate=1e-6),
        eval_every_n_steps=EVAL_EVERY,
        max_steps=NUM_BATCHES,
        mini_batch_size=BATCH_SIZE,
        train_micro_batch_size=_knob("TRAIN_MICRO_BATCH", 2),
        rollout_micro_batch_size=min(8, BATCH_SIZE * NUM_GENERATIONS),
        compute_logps_micro_batch_size=_knob("TRAIN_MICRO_BATCH", 2),
    ),
    rollout_config=base_rollout.RolloutConfig(
        max_prompt_length=MAX_PROMPT_LENGTH,
        max_tokens_to_generate=MAX_RESPONSE_LENGTH,
        kv_cache_size=MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH + 256,
        temperature=0.7,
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

trainer = agentic_grpo_learner.GRPOLearner(
    rl_engine=rl_engine,
    algo_config=grpo_config,
    chat_parser=parser.QwenChatTemplateParser(tokenizer, enable_thinking=False),
    **{
        **to_tunix(
            calculator_agent,
            reward_fn=calculator_reward,
            max_steps=3,
            tool_parser_name="qwen",
        ),
        "env_class": LoggingToolEnvironment,  # adds audit/rollouts.jsonl
    },
)

trainer.train(
    train_dataset=grain.MapDataset.source(ROWS).batch(BATCH_SIZE),
    eval_dataset=grain.MapDataset.source(EVAL_ROWS_DATA).batch(BATCH_SIZE),
)
print("TRAINING DONE; total episodes:", len(_rewards), flush=True)

# ----------------------------------------------------------------------------
# Post-run audit: did the reward flow through the tool?
# ----------------------------------------------------------------------------


def read_jsonl(filename):
    with open(os.path.join(AUDIT_DIR, filename)) as f:
        return [json.loads(line) for line in f]


all_episodes = read_jsonl("episodes.jsonl")
episodes = [e for e in all_episodes if e["split"] == "train"]
eval_episodes = [e for e in all_episodes if e["split"] == "eval"]
eval_curve = {}
for e in eval_episodes:
    eval_curve.setdefault(e["eval_step"], []).append(e["reward"])
eval_curve = {step: round(sum(v) / len(v), 4) for step, v in sorted(eval_curve.items())}
invocations = read_jsonl("tool_invocations.jsonl")

norm = lambda s: re.sub(r"\s+", "", s)
dataset_exprs = {norm(r["expression"]) for r in ROWS + EVAL_ROWS_DATA}
tool_results = {inv["result"] for inv in invocations}

quint = max(1, len(episodes) // 5)
early_eps, late_eps = episodes[:quint], episodes[-quint:]
mean_r = lambda eps: sum(e["reward"] for e in eps) / max(1, len(eps))

iq = max(1, len(invocations) // 5)
faithful = lambda invs: sum(norm(i["expression"]) in dataset_exprs for i in invs) / max(1, len(invs))
early_inv, late_inv = invocations[:iq], invocations[-iq:]

rewarded = [e for e in all_episodes if e["reward"] == 1.0]
from collections import defaultdict
_groups = defaultdict(list)
for e in episodes:
    _groups[e["question"]].append(e)
groups_all_identical = sum(1 for g in _groups.values() if len({e["action"] for e in g}) == 1)
groups_mixed_reward = sum(1 for g in _groups.values() if len({e["reward"] for e in g}) > 1)
suspects = [e for e in rewarded if e["expected"] not in tool_results]

summary = {
    "heldout_eval_accuracy_by_step": eval_curve,
    "eval_rows": EVAL_ROWS,
    "episodes": len(episodes),
    "eval_episodes": len(eval_episodes),
    "tool_invocations": len(invocations),
    "reward_mean_first_20pct": round(mean_r(early_eps), 4),
    "reward_mean_last_20pct": round(mean_r(late_eps), 4),
    "faithful_transcription_first_20pct": round(faithful(early_inv), 4),
    "faithful_transcription_last_20pct": round(faithful(late_inv), 4),
    "rewarded_episodes": len(rewarded),
    "rewarded_with_matching_tool_result": len(rewarded) - len(suspects),
    "mental_math_suspects": [e["seq"] for e in suspects],
    "grpo_groups": len(_groups),
    "grpo_groups_all_identical": groups_all_identical,
    "grpo_groups_with_reward_variance": groups_mixed_reward,
    "min_answer_digits": min(len(r["answer"]) for r in ROWS),
    "dataset_seed": DATASET_SEED,
    "tiers": TIERS,
}
with open(os.path.join(AUDIT_DIR, "summary.json"), "w") as f:
    json.dump(summary, f, indent=2)

print("[audit]", json.dumps(summary, indent=2), flush=True)
print(
    f"[audit] VERDICT: {len(rewarded) - len(suspects)}/{len(rewarded)} rewarded"
    " episodes have their exact answer present in a logged calculator result"
    " (answers are 9-10 digit integers; the reward channel requires the tool).",
    flush=True,
)
