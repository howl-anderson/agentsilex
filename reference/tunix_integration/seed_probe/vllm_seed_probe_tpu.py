"""Does vLLM (TPU / tpu-inference backend) give identical GRPO samples? See tunix#2398."""
import subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "vllm-tpu"], check=True)
# vllm-tpu brings its own torch; the image's torchaudio/torchvision are built
# against the old one and crash transformers' imports (undefined symbol)
subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchaudio", "torchvision"], check=False)
# vLLM itself imports torchvision, so reinstall the CPU build matching the new torch
_torch = subprocess.run([sys.executable, "-c", "import torch; print(torch.__version__.split('+')[0])"],
                        capture_output=True, text=True, check=True).stdout.strip()
_major, _minor = _torch.split(".")[:2]
_tv = f"0.{int(_minor) + 15}.*"  # torch 2.N pairs with torchvision 0.(N+15)
print("torch", _torch, "-> torchvision", _tv, flush=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", f"torchvision=={_tv}", "--no-deps",
                "--index-url", "https://download.pytorch.org/whl/cpu"], check=True)
BACKEND = "tpu"
LLM_KWARGS = {"dtype": "bfloat16"}
import json
import os
import time

from transformers import AutoTokenizer
import vllm
from vllm import LLM, SamplingParams

MODEL = "Qwen/Qwen3-0.6B"
NUM_PROMPTS = 8
NUM_GENERATIONS = 4
QUESTIONS = [f"What is {a} * {b} + {c}?" for a, b, c in [
    (14818, 34962, 20194), (96703, 86173, 93795), (52311, 70469, 18837),
    (30271, 99104, 45566), (61230, 28817, 77012), (84421, 13579, 24680),
    (45005, 60606, 11111), (71717, 32323, 90909)]][:NUM_PROMPTS]

tok = AutoTokenizer.from_pretrained(MODEL)
PROMPTS = [tok.apply_chat_template(
    [{"role": "system", "content": "You are a precise calculator assistant."},
     {"role": "user", "content": q}],
    tokenize=False, add_generation_prompt=True, enable_thinking=False) for q in QUESTIONS]

llm = LLM(model=MODEL, max_model_len=1024, **LLM_KWARGS)


def params(seed):
    # mirrors tunix VllmSampler: seed is only set when not None
    p = SamplingParams(temperature=0.7, top_p=1.0, max_tokens=96)
    if seed is not None:
        p.seed = seed
    return p


def run(mode, seed):
    groups = []
    for prompt in PROMPTS:
        if mode == "separate_calls":  # how tunix's agentic pipeline samples: one call per episode
            outs = [llm.generate([prompt], params(seed), use_tqdm=False)[0].outputs[0].text
                    for _ in range(NUM_GENERATIONS)]
        else:  # one call carrying the whole group
            outs = [o.outputs[0].text for o in
                    llm.generate([prompt] * NUM_GENERATIONS, params(seed), use_tqdm=False)]
        groups.append(outs)
    identical = sum(1 for g in groups if len(set(g)) == 1)
    distinct = sum(len(set(g)) for g in groups) / len(groups)
    return {"mode": mode, "seed": seed, "groups_all_identical": f"{identical}/{len(groups)}",
            "mean_distinct_per_group": round(distinct, 2), "sample_group": groups[0]}


results = {"backend": BACKEND, "vllm_version": vllm.__version__, "runs": []}
for mode in ("separate_calls", "batched_call"):
    for seed in (None, 1234):
        t = time.time()
        r = run(mode, seed)
        r["seconds"] = round(time.time() - t, 1)
        results["runs"].append(r)
        print(f"[probe] backend={BACKEND} mode={mode} seed={seed} "
              f"identical_groups={r['groups_all_identical']} distinct/group={r['mean_distinct_per_group']}",
              flush=True)

os.makedirs("/kaggle/working", exist_ok=True)
with open("/kaggle/working/vllm_seed_probe.json", "w") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)
print("[probe] DONE vllm", vllm.__version__, flush=True)
