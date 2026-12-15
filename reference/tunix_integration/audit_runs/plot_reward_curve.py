import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RUN = "v14_spark_gb10"
eps = [json.loads(l) for l in open(f"{RUN}/audit/episodes.jsonl")]
summary = json.load(open(f"{RUN}/audit/summary.json"))
train = [e for e in eps if e["split"] == "train"]
EPS_PER_STEP = 32
per_step = [sum(e["reward"] for e in train[i:i + EPS_PER_STEP]) / EPS_PER_STEP
            for i in range(0, len(train), EPS_PER_STEP)]
evals = {int(k): v for k, v in summary["heldout_eval_accuracy_by_step"].items()}

fig, ax = plt.subplots(figsize=(10, 5.2), dpi=130)
ax.plot(range(1, len(per_step) + 1), per_step, color="#9DB9D8", lw=1.2,
        label="Training reward per step (8 prompts × 4 samples)")
ax.plot(list(evals), list(evals.values()), "o-", color="#1F4E8C", lw=2.6, ms=7,
        label=f"Held-out accuracy ({summary['eval_rows']} unseen prompts × 4 samples)")
for step, acc in evals.items():
    ax.annotate(f"{acc:.2f}", (step, acc), xytext=(0, -16 if step == 0 else 9),
                textcoords="offset points", ha="center", color="#1F4E8C", fontsize=9)
ax.set_xlabel("GRPO training step (step 0 = untrained model)")
ax.set_ylabel("Exact-answer accuracy")
ax.set_ylim(0, 1.05)
ax.set_xlim(-0.5, len(per_step) + 0.5)
ax.set_title("Qwen3-0.6B learns reliable calculator tool calls with Tunix GRPO")
ax.grid(alpha=0.25)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.legend(loc="lower right", frameon=False)
fig.tight_layout()
fig.savefig("../../../media/tunix_rl_reward_curve.png")
print(evals)
