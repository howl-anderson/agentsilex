# Calculator tool-use RL with Tunix: full experiment report

This report covers the audited agentic-RL experiment for AgentSilex's Tunix
integration: what was trained, how, every run from v4 to v13, what went wrong,
and the final result. All numbers below are computed from the data in this
directory (`vN/audit/*.jsonl`), not copied from logs.

## Bottom line

On 64 questions never used for training, Qwen3-0.6B's exact-answer accuracy goes
from **0.457 before training to 0.992 after 25 GRPO steps** (0.969 by step 10).
The gain is in **tool-call formatting**. The untrained model usually knows it
should call the calculator, but it writes the call in a form the Tunix parser
rejects. Training teaches it the parseable form. None of the gain comes from
mental arithmetic: every rewarded episode's answer appears in a logged
calculator result, and the answers are 9–10 digit integers.

The current configuration (v14: 16 steps, sequences capped at 256 + 256 tokens)
reaches **0.36 → 0.98 by step 10** and takes **19 minutes** end to end on one
NVIDIA GB10 (DGX Spark-class) machine, with a 50 GB memory peak. The original
30-step run (v13) took 46 minutes on a free Kaggle TPU v5e-8 and gives the same
curve. Section 7 compares the hardware.

## 1. The task

- **Agent**: AgentSilex `Agent` with one `@tool` (`calculator(expression) -> str`,
  a restricted Python `eval`), converted to Tunix with `to_tunix()`.
- **Question**: `What is a * b + c?` with `a`, `b`, `c` random **5-digit**
  integers. Answers are 9–10 digit integers.
- **Episode**: at most 3 environment steps. The model calls the calculator, sees the
  result, then answers in plain text. The answer is final when the model replies
  without a tool call.
- **Reward**: 1.0 if the last integer in the final answer equals the true
  value exactly, otherwise 0.0. There is no partial credit and no format bonus.
- **Data**: 304 unique questions from seed `20260921`: 64 held-out evaluation
  questions plus 240 training questions (30 steps × 8). No expression or answer
  repeats, and evaluation and training questions do not overlap.

### Why 5-digit numbers

| Operand digits | Answer digits | Untrained accuracy | Problem |
|---|---|---|---|
| 3 (v4) | 6–7 | not measured | A 0.6B model might get some of these by mental math, so the audit is not clean |
| 4 (v10–v12) | 7–8 | 0.966 | Already solved: carries almost no learning signal |
| 6 (v10–v12) | 11–12 | 0.596 | Fine, but mixing it with 4-digit questions made the setup hard to explain |
| 8 (v5–v9) | 15–16 | 0.365 | Long numbers break output format (38% bare JSON) and exceed the model's copy fidelity, which caps accuracy |
| **5 (v13)** | **9–10** | **0.457** | Mid-range difficulty with room to learn; mental math is impossible |

## 2. Training setup (v13)

| Item | Value |
|---|---|
| Model | Qwen3-0.6B, bf16, thinking disabled (`QwenChatTemplateParser(enable_thinking=False)`) |
| Hardware | Kaggle TPU v5e-8, mesh `(fsdp=1, tp=8)` |
| Algorithm | Tunix `agentic_grpo_learner.GRPOLearner` |
| Batch | 8 prompts per step × 4 generations = 32 episodes per step |
| Steps | 30 |
| Optimizer | AdamW, learning rate 1e-6 |
| GRPO | beta (KL) 0.04 (default), epsilon 0.2 (default), 1 iteration per batch |
| Rollout | vanilla engine, temperature 0.7, top_p 1.0, max prompt 768 / response 512 tokens |
| Sampling seed | **fresh seed per sampler call** (see section 5; without it nothing learns) |
| Tool-call parser | `qwen` (`<tool_call>{...}</tool_call>` in model text) |
| Evaluation | 64 held-out prompts × 4 samples = 256 episodes, at steps 0, 5, 10, 15, 20, 25 |
| Episodes | 960 training + 1,536 evaluation = 2,496 |

## 3. Results (v13)

### Held-out accuracy (same 64 questions at every point)

| Step | Accuracy | Questions right in all 4 samples | Questions wrong in all 4 samples | Failed samples | Bare JSON / code block | Broken `<tool_call>` | Wrong number |
|---|---|---|---|---|---|---|---|
| **0 (untrained)** | **0.457** | 1 / 64 | 3 / 64 | 139 | 126 | 13 | 0 |
| 5 | 0.855 | 33 / 64 | 0 / 64 | 37 | 11 | 26 | 0 |
| 10 | 0.969 | 57 / 64 | 0 / 64 | 8 | 2 | 5 | 1 |
| 15 | 0.973 | 57 / 64 | 0 / 64 | 7 | 1 | 5 | 1 |
| 20 | 0.980 | 59 / 64 | 0 / 64 | 5 | 2 | 2 | 1 |
| **25** | **0.992** | 62 / 64 | 0 / 64 | 2 | 2 | 0 | 0 |

Failure types:
- **Bare JSON / code block**: the model outputs the tool call as JSON without the
  `<tool_call>` tag (sometimes inside a code fence), so the parser treats it as a
  final answer. This is the untrained model's main failure (126 of 139).
- **Broken `<tool_call>`**: the tag is present but malformed, for example a stray
  space before the `{`, junk tokens, or an empty `<tool_call></tool_call>` followed by JSON.
  This rises briefly at step 5 while the model moves from bare JSON to tagged
  calls, then disappears.
- **Wrong number**: one evaluation question (`96703 * 86173 + 93795`) where the
  model called the tool correctly but answered with the last operand (`93795`)
  instead of the tool result, which is a copy error. It happens in 1 of 4
  samples at steps 10, 15 and 20, and not at step 25.

### Training reward per step (8 new prompts × 4 samples each step)

| Step | Reward | Step | Reward | Step | Reward |
|---|---|---|---|---|---|
| 1 | 0.469 | 11 | 1.000 | 21 | 1.000 |
| 2 | 0.656 | 12 | 1.000 | 22 | 1.000 |
| 3 | 0.812 | 13 | 1.000 | 23 | 0.969 |
| 4 | 0.812 | 14 | 1.000 | 24 | 1.000 |
| 5 | 0.844 | 15 | 0.938 | 25 | 1.000 |
| 6 | 0.688 | 16 | 0.906 | 26 | 1.000 |
| 7 | 0.906 | 17 | 1.000 | 27 | 1.000 |
| 8 | 0.844 | 18 | 0.969 | 28 | 0.969 |
| 9 | 0.938 | 19 | 1.000 | 29 | 1.000 |
| 10 | 0.969 | 20 | 0.969 | 30 | 1.000 |

The mean over all 30 steps is 0.922, 0.714 in the first 20% of episodes and 0.995 in the last 20%.
Training reward is noisy (only 8 prompts per step). Use the held-out table above
to judge progress.

### GRPO learning signal

GRPO learns only from groups whose 4 samples get different rewards. In v13, 50 of
240 training groups had reward variance, and they are concentrated early: 7 of 8
groups at step 1, 6 at step 2, and 0–2 per step after step 10. The signal fading
out as the model converges is the expected pattern. 79 of 240 groups had 4
byte-identical samples. That is normal for a policy that is already confident,
and very different from the 100% identical groups caused by the seed bug.

### When to stop

Held-out accuracy reaches 0.969 at step 10. After that it gains 0.02 over 15 more
steps. **For a demo, 10–15 steps is enough.** 25 steps gets ~0.99.

### Wall time (v13)

| Milestone | Minutes since start |
|---|---|
| TPU ready (after pip install) | 2.0 |
| First training batch rewarded | 4.0 |
| Step-0 evaluation done | 7.2 |
| Training done (30 steps + 6 evals) | 45.9 |

That is about 1.3 minutes per step including evaluation. Kaggle queue time
before the start is not included and ranged from minutes to several hours.

## 3b. Final configuration (v14) on GB10

v14 is v13 with three default changes. The task, data seed, reward, learning rate
and audit are unchanged.

| Setting | v13 | v14 | Why |
|---|---|---|---|
| Steps | 30 | 16 | Accuracy is flat after step 10 in every run. 16 rather than 15 because the learner evaluates at the start of a step, so the step-15 eval only runs if step 16 exists |
| `MAX_PROMPT_LENGTH` | 768 | 256 | The rendered prompt is exactly 245 tokens for every question (system prompt, tool schema, question) |
| `MAX_RESPONSE_LENGTH` | 512 | 256 | Longest model output seen: 142 tokens (median 46 per episode). Tool output and chat markers fit in the rest |
| Micro batch | fixed 2 | `TRAIN_MICRO_BATCH` env (default 2) | Lets memory-limited GPUs use 1 |
| Audit directory | fixed `/kaggle/working/audit` | `AUDIT_DIR` env (same default) | Same script runs on Kaggle and locally |

Tunix pads **every** training sequence to `max_prompt_length +
max_response_length`, whatever its real length. Sequence caps therefore set the
memory and compute cost directly. Real episodes are about 300 tokens, so 768 + 512
was 1,280 tokens of mostly padding.

### v14 held-out accuracy (GB10)

| Step | Accuracy | Questions right in all 4 samples | Questions wrong in all 4 samples | Bare JSON | Broken `<tool_call>` | Wrong number | Other |
|---|---|---|---|---|---|---|---|
| **0** | **0.355** | 2 / 64 | 11 / 64 | 138 | 27 | 0 | 0 |
| 5 | 0.902 | 44 / 64 | 0 / 64 | 13 | 12 | 0 | 0 |
| 10 | 0.980 | 59 / 64 | 0 / 64 | 2 | 2 | 0 | 1 |
| **15** | **0.984** | 61 / 64 | 0 / 64 | 1 | 1 | 2 | 0 |

Training reward per step: 0.312, 0.438, 0.688, 0.875, 0.781, 0.781, 0.938,
0.906, 0.938, 1.000, 0.969, 1.000, 1.000, 0.969, 0.969, 1.000.

Audit: 1,259 / 1,259 rewarded episodes have their answer in a logged calculator
result, 0 mental-math suspects, 100% faithful transcription, and 43 of 128 GRPO
groups have reward variance. No sign of truncation: the longest final output is
113 characters and no episode ends in an unclosed JSON object. (Tunix's own
`clipped_completion_count` is not logged by this kernel.)

## 4. Audit: the gain is tool use, not mental arithmetic

The kernel logs every calculator call (`tool_invocations.jsonl`), every episode
(`episodes.jsonl`) and every environment step of every rollout (`rollouts.jsonl`).

| Check | v13 result |
|---|---|
| Rewarded episodes whose exact answer appears in a logged calculator result | **2,223 / 2,223** |
| Mental-math suspects (rewarded, answer never produced by the tool) | **0** |
| Tool-call expressions that exactly match a dataset expression | 100% (first and last 20% of calls) |
| Calculator calls returning `N/A` (unparseable expression) | 0 of 2,226 |
| Smallest answer | 9 digits |

The answers are unique across the dataset, so a match between a rewarded answer
and a logged tool result cannot be a coincidence. The model never received a
reward for a number the calculator did not produce.

## 5. Run history: what went wrong, and how it was found

| Run | Setup | Outcome | Lesson |
|---|---|---|---|
| v4 (2026-09-01) | 3-digit, lr 1e-6, 50 steps, 0.2 partial reward for any number | Reward curve 0.20 → 0.85 | **Not valid.** Same seed bug as v8–v11, and no audit data. The curve was data position plus partial credit, not learning |
| v5 | First audited version, 4/6/8-digit | Crashed at 170 s | Batched task fields are numpy arrays; `json.dumps` rejects them |
| v6 | Fix JSON serialization | Crashed | Non-string dataset fields (`int`) arrive as un-sliced arrays; keep rows string-only |
| v7 | Fix above, 50 steps | Reward 0.000 for all 1,600 episodes | `str(task["answer"])` gave `"['123']"`, which never matches. Zero gradient, so this became a **zero-learning control run**. Would-be accuracy 0.56 |
| v8 | Fix reward unwrapping | Overall 0.57, curve identical to v7's | No learning. At the time this was read as "lr too small" |
| v9 | lr 4e-6, 100 steps | Output lost (the next push replaced the downloadable version) | Download outputs before pushing a new version |
| v10 | 4/6-digit, lr 4e-6, 100 steps, per-step rollout log | First 20% 0.82 → last 20% 0.59 | Misread as "lr too high, junk tokens appear" |
| v11 | lr 2e-6, KL beta 0.1 | 0.85 → 0.61, same shape | **Root cause found:** 800/800 groups had 4 identical samples, and every question was all-right or all-wrong (618 / 182) |
| v12 | **Fresh sampler seed per call**, lr 1e-6, 100 steps | Last 20% 0.998; mean 0.996 after step 25; the 182 always-failed questions go 0.73 (early) → 0.997 (late); malformed calls 564 → 7 | First run that actually learns |
| v13 | 5-digit only, 64 held-out eval every 5 steps, 30 steps | Held-out 0.457 → 0.992 (TPU) | First run with a step-0 baseline |
| v13 on GB10 | same, micro batch 1 | 0.402 → 0.988; 51 min; 94 GB peak | First 30-step attempt with micro batch 2 ran out of memory at step 14 (needed 77 GB more) |
| v13 on GB10, 256 + 256 | same, sequence caps 256 + 256, micro batch 2 | 0.367 → 0.980; 28.6 min; 50 GB peak | Sequence caps drive memory |
| **v14** | 16 steps, 256 + 256 defaults | **0.355 → 0.984; 19 min on GB10** | Current demo run |

### The seed bug (the reason nothing learned before v12)

`RolloutConfig.seed` defaults to `None`, and Tunix's `Sampler.__call__` turns
`None` into `jax.random.PRNGKey(0)` **on every call**. The agentic pipeline
samples each episode in its own call, so all 4 generations of a prompt were
token-identical. Every GRPO group then had zero reward variance, every advantage
was zero, and the policy never changed. Nothing errored, and the reward curve
still moved because different steps got different prompts. Reported upstream as
[google/tunix#2398](https://github.com/google/tunix/issues/2398).
`kernel_v12.py` and `kernel_v13.py` work around it by patching
`Sampler.__call__` to pass a fresh seed per call. They also add a
`grpo_groups_all_identical` check to the audit so the bug cannot hide again.

## 6. Files

| Path | Contents |
|---|---|
| `kernel_v14.py` | The current kernel, identical to `../kaggle_kernel/kernel.py`. Runs on Kaggle TPU v5e-8 (`kaggle kernels push`) or a CUDA GPU (section 7) |
| `kernel_v10.py` … `kernel_v13.py` | Earlier kernels, kept for the history above |
| `v13_spark_gb10/`, `v13_spark_gb10_len512/`, `v14_spark_gb10/` | GB10 runs: audit data, timestamped log, and the exact script used |
| `vN/audit/training_data.jsonl` | Every dataset row (v13 adds `split`: `train` / `eval`) |
| `vN/audit/episodes.jsonl` | One line per episode: question, expected answer, final action, reward (v13 adds split and eval step) |
| `vN/audit/tool_invocations.jsonl` | One line per calculator call: expression and result |
| `vN/audit/rollouts.jsonl` | One line per environment step: group id, sample index, parsed action, tool output (v10+) |
| `vN/audit/summary.json` | The post-run audit computed inside the kernel |
| `vN/*.log` | Full Kaggle run log |
| `plot_reward_curve.py` | Draws `media/tunix_rl_reward_curve.png` (currently from `v14_spark_gb10/`) |

Runs kept: v7 (zero-learning control), v8, v10, v11 (seed bug, frozen-model
baselines), v12 (first working run), v13 (TPU), the three GB10 runs, and v14
(current). Every number in this report can be recomputed from these files.

## 7. Hardware: Kaggle TPU vs NVIDIA GB10

All runs use the same data seed and learning rate, with Qwen3-0.6B in bf16.

| | Kaggle TPU v5e-8 (v13) | GB10, v13, 768 + 512, micro 1 | GB10, v13, 256 + 256, micro 2 | **GB10, v14** |
|---|---|---|---|---|
| Steps | 30 | 30 | 30 | **16** |
| End to end | 46 min (incl. 2 min pip) | 51 min | 28.6 min | **18.7 min** |
| Memory peak | n/a (sharded over 8 chips) | 93.9 GB | 49.6 GB | 49.6 GB |
| Held-out step 0 → 10 | 0.457 → 0.969 | 0.402 → 0.980 | 0.367 → 0.980 | 0.355 → 0.980 |
| Queue before start | minutes to hours | none | none | none |

Why memory is high on one GPU: the dominant cost is the model's output logits
(about 152k vocabulary entries per token), kept in fp32 and duplicated for the
backward pass. On TPU v5e-8 the vocabulary is sharded 8 ways, so each chip holds
about an eighth. On a single GPU it all lands on one device. With 768 + 512 caps
and micro batch 2, step 14 asked for an extra 77 GB and ran out of memory.

### Running on a GB10 / CUDA GPU

The GB10 is aarch64 with CUDA 13 and 128 GB of memory shared by CPU and GPU.
Setup: a uv project in `reference/tunix_integration/` (`pyproject.toml` + `uv.lock`)
pins the exact versions of these runs (jax 0.11.2 + CUDA 13 plugin, tunix @ 0a9211e).

```bash
cd reference/tunix_integration
uv sync
AUDIT_DIR=$PWD/audit XLA_PYTHON_CLIENT_PREALLOCATE=false uv run python audit_runs/kernel_v14.py
```

- Tunix declares `jax[tpu]<0.11.1`, and `libtpu` has no aarch64 wheel. The uv project
  overrides that with `jax[cuda13]==0.11.2` (which worked for these runs) and drops `libtpu`.
- `XLA_PYTHON_CLIENT_PREALLOCATE=false` matters on a unified-memory machine. By
  default JAX grabs 75% of GPU memory at start (about 92 GB here), which is taken
  straight out of system RAM.
- The kernel skips its own `pip install` lines when tunix is already importable.
- After `TRAINING DONE` the process can hang on exit (tunix background threads).
  The results are already written by then, so kill it by PID. Do not use
  `pkill -f "python kernel"` over SSH, because it also matches the SSH shell's own
  command line.
