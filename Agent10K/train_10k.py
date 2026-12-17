"""CLI: train value-based + policy-based RL on the 10,000-word pool, evaluate, print the comparison.

    python train_10k.py                       # 10,000 episodes on a 10,000-word pool
    python train_10k.py --episodes 3000 --test-words 300 --qwen
"""

import sys
from pathlib import Path
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse, os, time
import numpy as np
from experiment_io import new_run_dir, write_bundle
from Agent10K.wordle10k import Pool, WordleEnv, SecretStream, load_pool
from Agent10K.agents10k import ValueAgent, PolicyAgent, EntropyAgent
from Agent10K.evaluate10k import evaluate, summarize

ap = argparse.ArgumentParser()
ap.add_argument("--words", type=int, default=10000)
ap.add_argument("--episodes", type=int, default=10000)
ap.add_argument("--algo", default="PPO", choices=["PPO", "REINFORCE"])
ap.add_argument("--test-words", type=int, default=500)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--save-dir", default=None, help="optional checkpoint folder; files are written in a unique run subfolder")
ap.add_argument("--qwen", action="store_true", help="also evaluate frozen Qwen on --qwen-words words")
ap.add_argument("--qwen-words", type=int, default=None, help="default: evaluate Qwen on all --test-words puzzles")
ap.add_argument("--results-dir", default="results")
ap.add_argument("--eval-seed", type=int, default=123)
a = ap.parse_args()
if a.words < 20 or a.episodes < 1 or not 1 <= a.test_words <= a.words:
    ap.error("require words >= 20, episodes >= 1 and 1 <= test-words <= words")
if a.qwen_words is not None and not 1 <= a.qwen_words <= a.test_words:
    ap.error("qwen-words must be between 1 and test-words")
run_dir = new_run_dir(a.results_dir, "extension")
save_dir = new_run_dir(a.save_dir, "checkpoints") if a.save_dir else run_dir / "models"
save_dir.mkdir(parents=True, exist_ok=True)

pool = Pool(load_pool(a.words)); env = WordleEnv(pool)
agents = {"value": ValueAgent(seed=a.seed), "policy": PolicyAgent(a.algo, seed=a.seed)}
gens = {k: ag.train(env, SecretStream(pool.n, a.seed), a.episodes) for k, ag in agents.items()}
for k, g in gens.items():                                    # trained one after the other here; the UI interleaves them
    t0 = time.time()
    for s in g:
        if s["episodes"] % (64 * 25) == 0 or s["episodes"] >= a.episodes:
            print(f"[{agents[k].short:6s}] {s['episodes']:6d}/{a.episodes}  win {s['win']:.0%}  guesses {s['guesses']:.2f}  return {s['ret']:6.2f}")
os.makedirs(save_dir, exist_ok=True)                       # save the trained agents so they can be reused without retraining
agents["value"].save(os.path.join(save_dir, "value_qlearning.pkl"), a.words)
agents["policy"].save(os.path.join(save_dir, f"policy_{a.algo.lower()}.pkl"), a.words)
print(f"saved trained agents to {save_dir}/")
players = {ag.name: ag for ag in agents.values()}
players["Entropy search (reference)"] = EntropyAgent()
limits = {}
if a.qwen:
    from Agent10K.agents10k import QwenAgent
    q = QwenAgent(pool); players = {q.name: q, **players}; limits[q.name] = (a.qwen_words or a.test_words)
words = [int(i) for i in np.random.default_rng(a.eval_seed).choice(pool.n, a.test_words, replace=False)]
res = evaluate(env, players, words, limits)
table, verdict, _ = summarize(res, {ag.name: ag.train_time for ag in agents.values()})
print("\n" + table.to_string() + "\n\n" + verdict.replace("**", ""))

write_bundle(run_dir, res, table, vars(a), players, [pool.words[i] for i in words])
(run_dir / "pool_words.txt").write_text("\n".join(pool.words) + "\n", encoding="utf-8")
print(f"Evidence saved to {run_dir}")
