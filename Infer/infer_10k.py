"""Use a trained agent (.pkl saved by train_10k.py) without retraining.

    python infer_10k.py --model models/policy_ppo.pkl --secret CRANE     # the agent plays a whole game on a known word
    python infer_10k.py --model models/value_qlearning.pkl               # random secret word
    python infer_10k.py --model models/policy_ppo.pkl --solve            # helper for a real Wordle game you are playing
"""

import sys
from pathlib import Path
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import random
import numpy as np
from Agent10K.wordle10k import Pool, WordleEnv, load_pool, play_game
from Agent10K.agents10k import load_agent

MARK = {2: "G", 1: "Y", 0: "-"}


def fmt(pat):
    return " ".join(MARK[p] for p in pat)


def parse_pattern(s):
    """'GY--G', 'gybbg', '21002' ... -> (2,1,0,0,2).  G/2 = right place, Y/1 = wrong place, B/-/./0 = absent."""
    m = {"g": 2, "y": 1, "b": 0, "x": 0, "-": 0, ".": 0, "2": 2, "1": 1, "0": 0}
    s = s.strip().lower()
    return tuple(m[c] for c in s) if len(s) == 5 and all(c in m for c in s) else None


def play_known(agent, pool, secret):
    """The agent plays one full game against a secret word we know."""
    rec = play_game(WordleEnv(pool), agent, pool.idx[secret])
    print(f"Secret: {secret}")
    for g, p, n in zip(rec["guesses"], rec["patterns"], rec["left_after"]):
        print(f"  {g}  {fmt(p)}   {n:,} words left")
    print(("Solved in %d guesses." % rec["turns"]) if rec["won"] else "Not solved.")


def apply_feedback(env, g, pattern):
    """Update the game state with a guess and its colours (the secret is unknown, so env.step cannot be used)."""
    p = env.pool
    code = sum(d * 3 ** i for i, d in enumerate(pattern))
    env.cand = env.cand[p.fb(g, env.cand)[0] == code]
    env.cand_mask[:] = False
    env.cand_mask[env.cand] = True
    env.used[g] = True
    env.tried[p.arr[g]] = True
    env.turns_left -= 1
    env.guesses.append(g); env.patterns.append(pattern); env.left.append(len(env.cand))


def solve(agent, pool):
    """Interactive helper: the agent suggests a guess, you type what you played and the colours you got."""
    env = WordleEnv(pool)
    env.reset(0)                                  # secret is unknown; only the candidate list is tracked
    rng = np.random.default_rng(0)
    print("Colours: G = green (right place), Y = yellow (wrong place), B or - = grey (absent). Example: GY--B\n")
    while env.turns_left > 0:
        obs = env.observe(rng)
        g = agent.act(env, obs)
        print(f"Suggested guess: {pool.words[g]}   ({len(env.cand):,} possible answers left, {env.turns_left} guesses left)")
        if len(env.cand) <= 10:
            print("  possible answers:", ", ".join(pool.words[i] for i in env.cand))
        w = input("Word you played (Enter = the suggestion): ").strip().upper() or pool.words[g]
        if w not in pool.idx or env.used[pool.idx[w]]:
            print(f"  '{w}' is not in the word list or was already used, try again.\n"); continue
        pat = None
        while pat is None:
            pat = parse_pattern(input(f"Colours you got for {w}: "))
        apply_feedback(env, pool.idx[w], pat)
        if pat == (2, 2, 2, 2, 2):
            print(f"\nSolved in {len(env.guesses)} guesses!"); return
        if len(env.cand) == 0:
            print("\nNo word in the list matches that feedback. Check the colours you typed."); return
        print()
    print("Out of guesses.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="path to a .pkl saved by train_10k.py")
    ap.add_argument("--secret", help="known secret word for the agent to play against")
    ap.add_argument("--solve", action="store_true", help="interactive helper for a real game")
    a = ap.parse_args()

    agent = load_agent(a.model)                                        # weights restored, no training
    pool = Pool(load_pool(agent.n_words))                              # same pool size as in training (features depend on it)
    print(f"Loaded {agent.name} (trained {agent.episodes:,} games, pool {pool.n:,} words)\n")
    if a.solve:
        solve(agent, pool)
    else:
        secret = (a.secret or random.choice(pool.words)).upper()
        if secret not in pool.idx:
            raise SystemExit(f"'{secret}' is not in the {pool.n:,}-word pool.")
        play_known(agent, pool, secret)
