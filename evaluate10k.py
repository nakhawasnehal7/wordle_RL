"""Paired evaluation on the 10,000-word pool + an automatic 'which one is better' verdict."""
import numpy as np, pandas as pd
from wordle10k import play_game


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
    names = list(results)
    by_word = {n: {g["secret"]: g for g in gs} for n, gs in results.items()}
    common = set.intersection(*[set(d) for d in by_word.values()])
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
                     "Decision time (ms, median)": f"{np.median([t for g in own for t in g['times']])*1e3:.2f}"})
    table = pd.DataFrame(rows).set_index("Player")
    return table, verdict(det, len(common), len(shared_wins)), det


def verdict(det, n_common, n_shared):
    names = list(det)
    best = max(names, key=lambda n: det[n]["ret"])
    fewest = min((n for n in names if not np.isnan(det[n]["turns"])), key=lambda n: det[n]["turns"], default=None)
    top_win = max(names, key=lambda n: det[n]["win"])
    lines = [f"**Best overall (highest mean return, the RL objective): {best}**",
             f"Highest win rate: {top_win} ({100*det[top_win]['win']:.1f}%).  "
             + (f"Fewest guesses on the {n_shared} shared wins: {fewest} ({det[fewest]['turns']:.2f})." if fewest else "")]
    ranked = sorted(names, key=lambda n: -det[n]["ret"])
    if len(ranked) > 1:
        a, b = ranked[0], ranked[1]
        overlap = det[a]["ci"][0] <= det[b]["ci"][1] and det[b]["ci"][0] <= det[a]["ci"][1]
        lines.append(f"{a} vs {b}: win-rate 95% intervals " + ("**overlap**, so the win-rate gap is not statistically clear on "
                     f"{n_common} words (test more words)." if overlap else f"**do not overlap**, so {a} is reliably ahead on {n_common} words."))
    return "\n\n".join(lines)
