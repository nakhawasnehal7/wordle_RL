"""Value-based vs policy-based RL on Wordle: Q-learning vs REINFORCE vs PPO (Entropy search as reference).

    python compare_rl.py                 # 3 seeds each, prints a table, saves rl_comparison.png
"""

import sys
from pathlib import Path
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import pickle
from experiment_io import new_run_dir, write_bundle
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from Agent10K.core import WordleSim, ANSWERS
from players import EntropyPlayer, QLearningPlayer, QwenPlayer
from Agent10K.policy_gradient import train_reinforce, train_ppo
from evaluate import run, summarize

ap = argparse.ArgumentParser()
ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
ap.add_argument("--q-episodes", type=int, default=50000)
ap.add_argument("--out", default=None)
ap.add_argument("--ppo-iterations", type=int, default=300)
ap.add_argument("--reinforce-iterations", type=int, default=600)
ap.add_argument("--results-dir", default="results")
ap.add_argument("--qwen", action="store_true")
a = ap.parse_args()
if min(a.q_episodes, a.ppo_iterations, a.reinforce_iterations) < 1:
    ap.error("training budgets must be positive")
run_dir = new_run_dir(a.results_dir, "primary_comparison")
if a.out and Path(a.out).exists():
    ap.error("refusing to overwrite an existing figure")
figure_path = a.out or str(run_dir / "rl_comparison.png")

agents = {"Q-learning": [], "REINFORCE": [], "PPO": []}
for s in a.seeds:
    agents["Q-learning"].append(QLearningPlayer(WordleSim(), seed=s).train(a.q_episodes, log_every=max(1, a.q_episodes // 60)))
    agents["REINFORCE"].append(train_reinforce(seed=s, iterations=a.reinforce_iterations))
    agents["PPO"].append(train_ppo(seed=s, iterations=a.ppo_iterations))
    print(f"seed {s} trained: " + " | ".join(f"{n} {v[-1].train_time:.1f}s" for n, v in agents.items()))

players = {"Entropy": [EntropyPlayer()], **agents}
if a.qwen:
    players["Qwen"] = [QwenPlayer(WordleSim())]
results = run(players)
table, _ = summarize(results, {n: [p.train_time for p in v] for n, v in agents.items()})
table.insert(3, "Practice games", [f"{agents[n][0].episodes:,}" if n in agents else "—" for n in table.index])
print("\n" + table.to_string())

fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
col = {"Q-learning": "#e07b39", "REINFORCE": "#4c78a8", "PPO": "#2a9d5c"}
for n, v in agents.items():
    for k, (idx, title) in enumerate([(2, "Win rate during training (%)"), (1, "Mean episode return")]):
        ys = np.mean([[h[idx] for h in p.history] for p in v], axis=0) * (100 if idx == 2 else 1)
        xs = [h[0] for h in v[0].history]
        window = min(5, len(ys))
        smooth = np.convolve(ys, np.ones(window) / window, mode="valid")
        ax[k].plot(xs[len(xs) - len(smooth):], smooth, label=n, color=col[n]); ax[k].set_title(title)
        ax[k].set_xlabel("practice games"); ax[k].set_xscale("log")
ax[0].legend(); plt.tight_layout(); plt.savefig(figure_path, dpi=150)
print("saved", figure_path)

for name, ps in agents.items():
    for seed, agent in zip(a.seeds, ps):
        with (run_dir / f"{name.lower()}_seed_{seed}.pkl").open("xb") as f:
            pickle.dump(agent, f)
write_bundle(run_dir, results, table, vars(a), {n: ps[0] for n, ps in players.items()}, ANSWERS)
print(f"Frozen-policy evaluation and evidence saved to {run_dir}")
