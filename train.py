"""CLI: train Q-learning (3 seeds), evaluate vs Entropy (and optionally Qwen), save the Q-table."""
import argparse
from core import WordleSim
from players import EntropyPlayer, QLearningPlayer, QwenPlayer
from evaluate import run, summarize

ap = argparse.ArgumentParser()
ap.add_argument("--episodes", type=int, default=50000)
ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
ap.add_argument("--out", default="q_table.pkl")
ap.add_argument("--qwen", action="store_true", help="also evaluate frozen Qwen (needs torch + transformers + download)")
a = ap.parse_args()

qs = []
for s in a.seeds:
    q = QLearningPlayer(WordleSim(), seed=s).train(a.episodes)
    print(f"seed {s}: {a.episodes} games in {q.train_time:.2f}s, {len(q.Q)} states, "
          f"last-block win rate {q.history[-1][2]:.0%}")
    qs.append(q)
qs[0].save(a.out); print("saved", a.out)

players = {"Entropy": [EntropyPlayer()], "Q-learning": qs}
if a.qwen:
    players = {"Qwen": [QwenPlayer(WordleSim())], **players}
table, _ = summarize(run(players), {"Q-learning": [q.train_time for q in qs]})
print(table.to_string())
