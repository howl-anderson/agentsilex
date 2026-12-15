# Tunix integration — reference implementation

Working reference for the Tunix agentic RL integration, kept OUT of the
package (`src/`) on purpose: the real implementation is being hand-written,
and these files exist to consult, copy from, and test against.

All three files were verified working end-to-end on 2026-08-31 against
tunix @ upstream main (795635a), on macOS with CPU-only JAX.

## Files

- `tunix_adapter.py` — the adapter, formerly `src/agentsilex/integrations/tunix.py`.
  Two functions: `as_tunix_tool(FunctionTool) -> type[BaseTool]` (class factory)
  and `to_tunix(agent, *, reward_fn, max_steps, tool_parser_name) -> dict`
  returning `agent_class / agent_kwargs / env_class / env_kwargs` for Tunix
  learners. ~100 lines.
- `test_tunix_integration_e2e.py` — end-to-end tests, formerly in `tests/`.
  Drives Tunix's REAL `TrajectoryCollectEngine` + `ToolAgent` + `ToolEnvironment`
  with a scripted `model_call` (no JAX model needed), exercising: tool schema
  injection into the system prompt, Qwen-format tool-call parsing, execution of
  agentsilex `@tool` functions, reward computation, and trajectory shape.
  **Use this as the TDD target for the hand-written implementation**: restore it
  to `tests/` (it imports `agentsilex.integrations.tunix.to_tunix` — adjust the
  import to wherever the new implementation lives) and make it green.
- `tunix_rl_demo.py` — north-star demo, formerly `demo/tunix_rl_demo.py`.
  The full lifecycle: define agent once → train with Tunix GRPO → serve the
  checkpoint (vLLM) → run the same agent with Runner via LiteLLM.

## Hard-won facts about Tunix's API (save yourself the spelunking)

- Learners (`GRPOLearner` / `AgenticRLLearner`) accept `agent_class`,
  `agent_kwargs`, `env_class`, `env_kwargs` and construct per-sample pairs as
  `agent_class(**{"system_prompt": cfg.system_prompt, **agent_kwargs})` and
  `env_class(single_example, group_id=..., pair_index=..., **env_kwargs)` —
  so `env_kwargs` must NOT contain `group_id`/`pair_index` (asserted upstream),
  and `agent_kwargs["system_prompt"]` overrides the config's.
- `ToolManager(tool_map)` takes **classes**, not instances, and instantiates
  them as `cls(name=name, description=cls.__doc__ or fallback)` — a generated
  wrapper class must accept those kwargs and carry the tool description in
  `__doc__`.
- `BaseTool` uses an immutable metaclass: set attributes only in `__init__`.
- Episode termination: the model ends by answering in PLAIN TEXT (the parser's
  fallback wraps it into `finish(response=...)`). An explicit
  `<tool_call>{"name": "finish", ...}</tool_call>` crashes upstream
  (`_extract_llm_answer` gets JSON-string arguments) — reported as
  google/tunix#2050, fix PR google/tunix#2049.
- `reward_fn` is called by `ToolEnvironment` as
  `reward_fn(task=<dataset row>, action=<final answer str>) -> float`.
- Tool-calls are parsed from raw model TEXT via `ToolParser` ("qwen"/"gemini") —
  not API-native function calling. Match the parser to the model family being
  trained, and keep train/serve prompt formats aligned.
- `TrajectoryCollectEngine(agent, env, model_call=...)`; `model_call` receives
  `(chat_completions, env, max_generation_steps=...)` and returns a
  `base_rollout.RolloutOutput` (dataclass: text, logits, tokens,
  left_padded_prompt_tokens, logprobs).
- agentsilex tools with a `context` parameter: no Runner context exists during
  training — inject `{}` (see `as_tunix_tool`).
- Agents with handoffs have no Tunix equivalent — reject explicitly.
- `RolloutConfig` must set `return_logprobs=True` — the agentic learner
  defaults to `use_rollout_logps=True` and hard-fails at construction otherwise.
- Batch-size units are PROMPTS, not episodes: set
  `mini_batch_size = BATCH_SIZE`; the micro batch sizes must divide
  `BATCH_SIZE`, and `compute_logps_micro_batch_size` must equal
  `train_micro_batch_size` (both enforced with explicit ValueErrors).
- Dataset rows must carry a `"prompts"` key (learner reads it for logging even
  when ToolAgent only consumes `"question"`) — set it to `""` like the
  frozenlake example does.
- Dataset rows must contain STRING fields only. `grain`'s `.batch()` collates
  each column, and non-string fields (e.g. an `int`) reach `reward_fn` inside
  `task` as un-sliced 1-D arrays — `int(task[...])` then dies with "only
  0-dimensional arrays can be converted to Python scalars" (kernel v6,
  2026-09-22). Encode extra metadata into a string field, or derive it
  post-hoc from the logged strings.
- If `reward_fn` (or a tool) writes JSON logs, serialize with a
  `default=lambda o: o.item() if hasattr(o, "item") else str(o)` — batched
  task fields come through as numpy types that plain `json.dumps` rejects
  (kernel v5, 2026-09-21).
- **Vanilla rollout + agentic learner = NO LEARNING by default.**
  `RolloutConfig.seed` defaults to `None`, which `Sampler.__call__` turns
  into `PRNGKey(0)` on every call. Agentic rollouts sample each episode in
  its own call, so all `num_generations` samples of a prompt are
  token-identical, every GRPO group has zero reward variance, advantages are
  all 0 and the policy never moves. Audit of v8/v10/v11 (2026-09-23): 800/800
  groups identical. Any reward "curve" from such a run is just which prompts
  landed in which step. Fix: give each sampler call a fresh seed (see
  `audit_runs/kernel_v12.py`), and always audit group diversity.
  Other rollout engines. `seed_probe/` measured these on Kaggle (2026-09-25):
  Qwen3-0.6B, 8 prompts, 4 samples each, temperature 0.7, with `seed` set on
  requests the way tunix's `VllmSampler` sets it. The table gives how many of
  the 8 groups had all 4 samples identical:

  | Engine | `seed=None` | `seed=1234` | Source |
  |---|---|---|---|
  | vanilla (tunix) | 8/8 identical (bug) | 8/8 identical | audit runs v8/v10/v11 |
  | vLLM 0.30.0, GPU (T4) | 0/8 | **8/8 identical** | measured, separate and batched calls |
  | vLLM (vllm-tpu), TPU v5e-8 | 0/8 | raises `ValueError: JAX does not support per-request seed.` | measured, separate calls |
  | sglang-jax | varied (inferred) | identical (inferred) | source only, 11248f5 |

  With vLLM, `seed` must stay `None`. A fixed seed silently kills GRPO on GPU and
  fails loudly on TPU. The TPU error comes from
  `tpu_inference/platforms/tpu_platform.py:validate_request`.
- `reward_fn`'s `task` fields are 1-ELEMENT numpy arrays, not scalars.
  `str(task["answer"])` renders as `"['123']"` and silently never matches —
  kernel v7 (2026-09-22) trained 50 full steps with reward pinned to 0.0 and
  zero gradient this way. Unwrap first (`.tolist()`, then take `[0]`) before
  comparing or logging. (v4 only worked by accident: `==` on the raw array
  did an elementwise compare whose 1-element result is truthy.)

## Installing tunix for the e2e test (macOS / CPU)

`pip install google-tunix` fails on macOS because the hard `jax[tpu]` dep pulls
libtpu (Linux-only wheels) — see google/tunix#2047. Workaround used here:

```
uv pip install --no-deps -e ../tunix
uv pip install "jax<0.11.1" flax optax jaxtyping absl-py perfetto \
    google-metrax sentencepiece "safetensors<0.8" pillow
```

The test is `importorskip("tunix")`-guarded, so CI without tunix skips it.
`pyproject.toml` declares the extra as
`google-tunix>=0.1.7; sys_platform == 'linux'` (0.1.8 is not on PyPI yet, and a
universal resolver like uv chokes on unguarded platforms).
