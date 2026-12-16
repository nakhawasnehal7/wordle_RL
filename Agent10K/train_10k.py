"""CLI: train value-based + policy-based RL on the 10,000-word pool, evaluate, print the comparison.

    python train_10k.py                       # 10,000 episodes on a 10,000-word pool
    python train_10k.py --episodes 3000 --test-words 300 --qwen
"""
import argparse, os, time
import numpy as np
from wordle10k import Pool, WordleEnv, SecretStream, load_pool
from agents10k import ValueAgent, PolicyAgent, EntropyAgent
from evaluate10k import evaluate, summarize

ap = argparse.ArgumentParser()
ap.add_argument("--words", type=int, default=10000)
ap.add_argument("--episodes", type=int, default=10000)
ap.add_argument("--algo", default="PPO", choices=["PPO", "REINFORCE"])
ap.add_argument("--test-words", type=int, default=500)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--save-dir", default="models", help="folder for the trained agents (.pkl)")
ap.add_argument("--qwen", action="store_true", help="also evaluate frozen Qwen on --qwen-words words")
ap.add_argument("--qwen-words", type=int, default=50)
a = ap.parse_args()

pool = Pool(load_pool(a.words)); env = WordleEnv(pool)
agents = {"value": ValueAgent(seed=a.seed), "policy": PolicyAgent(a.algo, seed=a.seed)}
gens = {k: ag.train(env, SecretStream(pool.n, a.seed), a.episodes) for k, ag in agents.items()}
for k, g in gens.items():                                    # trained one after the other here; the UI interleaves them
    t0 = time.time()
    for s in g:
        if s["episodes"] % (64 * 25) == 0 or s["episodes"] >= a.episodes:
            print(f"[{agents[k].short:6s}] {s['episodes']:6d}/{a.episodes}  win {s['win']:.0%}  guesses {s['guesses']:.2f}  return {s['ret']:6.2f}")
os.makedirs(a.save_dir, exist_ok=True)                       # save the trained agents so they can be reused without retraining
agents["value"].save(os.path.join(a.save_dir, "value_qlearning.pkl"), a.words)
agents["policy"].save(os.path.join(a.save_dir, f"policy_{a.algo.lower()}.pkl"), a.words)
print(f"saved trained agents to {a.save_dir}/")
players = {ag.name: ag for ag in agents.values()}
players["Entropy search (reference)"] = EntropyAgent()
limits = {}
if a.qwen:
    from agents10k import QwenAgent
    q = QwenAgent(pool); players = {q.name: q, **players}; limits[q.name] = a.qwen_words
words = [int(i) for i in np.random.default_rng(123).choice(pool.n, a.test_words, replace=False)]
res = evaluate(env, players, words, limits)
table, verdict, _ = summarize(res, {ag.name: ag.train_time for ag in agents.values()})
print("\n" + table.to_string() + "\n\n" + verdict.replace("**", ""))
