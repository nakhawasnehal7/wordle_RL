"""Paired evaluation: every player plays the same 20 answers."""
import numpy as np, pandas as pd
from Agent10K.core import ANSWERS, WordleSim, play_game


def run(players_by_name, answers=ANSWERS):
    """players_by_name: {name: [player, ...]} (several entries = several seeds). -> {name: [[game,...], ...]}"""
    sim = WordleSim()
    return {n: [[play_game(p, sim, w) for w in answers] for p in ps] for n, ps in players_by_name.items()}


def summarize(results, train_times=None):
    """Win rate, mean turns on shared wins (puzzles ALL players solved), decision time, training time."""
    names = list(results)
    solved = lambda gs: {g["secret"] for g in gs if g["won"]}
    n_runs = max(len(v) for v in results.values())
    per = {n: dict(win=[], turns=[], dec=[], full_turns=[], ret=[]) for n in names}
    for i in range(n_runs):
        runs = {n: results[n][min(i, len(results[n]) - 1)] for n in names}
        shared = set.intersection(*[solved(g) for g in runs.values()])
        for n, gs in runs.items():
            per[n]["win"].append(np.mean([g["won"] for g in gs]))
            per[n]["full_turns"].append(np.mean([g["turns"] for g in gs if g["won"]]) if any(g["won"] for g in gs) else np.nan)
            per[n]["ret"].append(np.mean([g["ret"] for g in gs]))
            per[n]["turns"].append(np.mean([g["turns"] for g in gs if g["secret"] in shared]) if shared else np.nan)
            per[n]["dec"] += [t for g in gs for t in g["times"]]
    ms = lambda v, f: f"{f(np.mean(v))}" + (f" ± {f(np.std(v))}" if len(v) > 1 else "")
    rows = []
    for n in names:
        tt = (train_times or {}).get(n)
        rows.append({"Player": n,
                     "Win rate": ms(per[n]["win"], lambda x: f"{100*x:.0f}%"),
                     "Mean return (all puzzles)": ms(per[n]["ret"], lambda x: f"{x:.2f}"),
                     "Mean turns (own wins)": ms(per[n]["full_turns"], lambda x: f"{x:.2f}"),
                     "Shared-win mean turns": ms(per[n]["turns"], lambda x: f"{x:.2f}"),
                     "Training time (s)": ms(tt, lambda x: f"{x:.2f}") if tt else "—",
                     "Decision time (ms, median)": f"{np.median(per[n]['dec'])*1e3:.3f}"})
    return pd.DataFrame(rows).set_index("Player"), per
