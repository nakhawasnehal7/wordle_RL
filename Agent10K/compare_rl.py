"""Value-based vs policy-based RL on Wordle: Q-learning vs REINFORCE vs PPO (Entropy search as reference).

    python compare_rl.py                 # 3 seeds each, prints a table, saves rl_comparison.png
"""
import argparse
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from core import WordleSim
from players import EntropyPlayer, QLearningPlayer
from policy_gradient import train_reinforce, train_ppo
from evaluate import run, summarize

ap = argparse.ArgumentParser()
ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
ap.add_argument("--q-episodes", type=int, default=50000)
ap.add_argument("--out", default="rl_comparison.png")
a = ap.parse_args()

agents = {"Q-learning": [], "REINFORCE": [], "PPO": []}
for s in a.seeds:
    agents["Q-learning"].append(QLearningPlayer(WordleSim(), seed=s).train(a.q_episodes, log_every=a.q_episodes // 60))
    agents["REINFORCE"].append(train_reinforce(seed=s))
    agents["PPO"].append(train_ppo(seed=s))
    print(f"seed {s} trained: " + " | ".join(f"{n} {v[-1].train_time:.1f}s" for n, v in agents.items()))

players = {"Entropy": [EntropyPlayer()], **agents}
table, _ = summarize(run(players), {n: [p.train_time for p in v] for n, v in agents.items()})
table.insert(3, "Practice games", ["—"] + [f"{agents[n][0].episodes:,}" for n in agents])
print("\n" + table.to_string())

fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
col = {"Q-learning": "#e07b39", "REINFORCE": "#4c78a8", "PPO": "#2a9d5c"}
for n, v in agents.items():
    for k, (idx, title) in enumerate([(2, "Win rate during training (%)"), (1, "Mean episode return")]):
        ys = np.mean([[h[idx] for h in p.history] for p in v], axis=0) * (100 if idx == 2 else 1)
        xs = [h[0] for h in v[0].history]
        smooth = np.convolve(ys, np.ones(5) / 5, mode="valid")
        ax[k].plot(xs[len(xs) - len(smooth):], smooth, label=n, color=col[n]); ax[k].set_title(title)
        ax[k].set_xlabel("practice games"); ax[k].set_xscale("log")
ax[0].legend(); plt.tight_layout(); plt.savefig(a.out, dpi=150)
print("saved", a.out)
