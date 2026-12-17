"""CLI: train Q-learning (3 seeds), evaluate vs Entropy (and optionally Qwen), save the Q-table."""
import argparse
from experiment_io import new_run_dir, write_bundle
from Agent10K.core import WordleSim, ANSWERS
from players import EntropyPlayer, QLearningPlayer, QwenPlayer
from evaluate import run, summarize

ap = argparse.ArgumentParser()
ap.add_argument("--episodes", type=int, default=50000)
ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
ap.add_argument("--out", default=None)
ap.add_argument("--qwen", action="store_true", help="also evaluate frozen Qwen (needs torch + transformers + download)")
ap.add_argument("--results-dir", default="results")
a = ap.parse_args()
if a.episodes < 1:
    ap.error("episodes must be positive")
run_dir = new_run_dir(a.results_dir, "primary_q")

qs = []
for s in a.seeds:
    q = QLearningPlayer(WordleSim(), seed=s).train(a.episodes, log_every=max(1, min(1000, a.episodes)))
    print(f"seed {s}: {a.episodes} games in {q.train_time:.2f}s, {len(q.Q)} states, "
          f"last-block win rate {q.history[-1][2]:.0%}")
    qs.append(q)
for q in qs:
    q.save(run_dir / f"q_seed_{q.seed}.pkl")
if a.out:
    from pathlib import Path
    if Path(a.out).exists():
        raise FileExistsError("Refusing to overwrite an existing checkpoint: " + a.out)
    qs[0].save(a.out)

players = {"Entropy": [EntropyPlayer()], "Q-learning": qs}
if a.qwen:
    players = {"Qwen": [QwenPlayer(WordleSim())], **players}
results = run(players)
table, _ = summarize(results, {"Q-learning": [q.train_time for q in qs]})
print(table.to_string())

write_bundle(run_dir, results, table, vars(a), {n: ps[0] for n, ps in players.items()}, ANSWERS)
print(f"Evidence saved to {run_dir}")
