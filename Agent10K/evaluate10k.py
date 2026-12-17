"""Paired evaluation on the 10,000-word pool + an automatic 'which one is better' verdict."""

import sys
from pathlib import Path
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np, pandas as pd
from Agent10K.wordle10k import play_game


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def evaluate(env, agents, words, limits=None, progress=None):
    """agents: {name: agent}. Every agent plays the SAME words in the same order (Qwen may be limited to the first N).
    -> {name: [game record, ...]}"""
    limits, out = limits or {}, {}
    total = sum(min(len(words), limits.get(n, len(words))) for n in agents)
    done = 0
    for name, agent in agents.items():
        out[name] = []
        for w in words[: limits.get(name, len(words))]:
            out[name].append(play_game(env, agent, w))
            done += 1
            if progress and (done % 10 == 0 or done == total):
                progress(done / total, f"{name}: {len(out[name])} / {min(len(words), limits.get(name, len(words)))} words")
    return out


def summarize(results, train_times=None):
    """Returns (table, verdict_text, details). 'Common words' = the words EVERY player was tested on, so the numbers are paired."""
    if not results or any(not gs for gs in results.values()):
        raise ValueError("Every player must have at least one evaluation game")
    names = list(results)
    by_word = {n: {g["secret"]: g for g in gs} for n, gs in results.items()}
    common = set.intersection(*[set(d) for d in by_word.values()])
    if not common:
        raise ValueError("Players must have common evaluation words")
    shared_wins = {w for w in common if all(by_word[n][w]["won"] for n in names)}
    rows, det = [], {}
    for n in names:
        own, com = results[n], [by_word[n][w] for w in common]
        wins = sum(g["won"] for g in own)
        lo, hi = wilson(wins, len(own))
        cw = sum(g["won"] for g in com)
        clo, chi = wilson(cw, len(com))
        dist = np.bincount([g["turns"] if g["won"] else 7 for g in com], minlength=8)[1:8]      # 1..6 solved, 7 = failed
        det[n] = dict(win=cw / len(com), ci=(clo, chi), ret=float(np.mean([g["ret"] for g in com])), dist=dist,
                      turns=float(np.mean([by_word[n][w]["turns"] for w in shared_wins])) if shared_wins else float("nan"))
        tt = (train_times or {}).get(n)
        rows.append({"Player": n, "Words tested": len(own),
                     "Win rate (own words)": f"{100*wins/len(own):.1f}%  [{100*lo:.0f}–{100*hi:.0f}]",
                     f"Win rate ({len(common)} common words)": f"{100*det[n]['win']:.1f}%",
                     "Mean guesses on shared wins": f"{det[n]['turns']:.2f}",
                     "Mean return (common)": f"{det[n]['ret']:.2f}",
                     "Training time (s)": f"{tt:.1f}" if tt else "— (not trained)",
                     "Selection time (ms, median)": f"{np.median([t for g in com for t in g['times']])*1e3:.2f}",
                     "End-to-end turn (ms, median)": f"{np.median([t for g in com for t in g.get('end_to_end_turn_times', [])])*1e3:.2f}"})
    table = pd.DataFrame(rows).set_index("Player")
    return table, verdict(det, len(common), len(shared_wins)), det


def verdict(det, n_common, n_shared):
    names = list(det)
    best = max(names, key=lambda n: det[n]["ret"])
    fewest = min((n for n in names if not np.isnan(det[n]["turns"])), key=lambda n: det[n]["turns"], default=None)
    top_win = max(names, key=lambda n: det[n]["win"])
    lines = [f"**Highest observed mean return (the RL objective): {best}**",
             f"Highest win rate: {top_win} ({100*det[top_win]['win']:.1f}%).  "
             + (f"Fewest guesses on the {n_shared} shared wins: {fewest} ({det[fewest]['turns']:.2f})." if fewest else "")]
    lines.append("Win-rate intervals are descriptive; interval overlap is not a paired significance test. "
                 "No statistical superiority claim is made. Timing excludes model loading; end-to-end turns include observation preparation and game updates.")
    return "\n\n".join(lines)
