"""Scalable Wordle environment (works with a 10,000-word pool).

Why a new engine?  The 20-word research game can keep a Q-table keyed by "the exact set of remaining
words".  With 10,000 words that state space is astronomically large, so every agent here sees the
game through a small, fixed-size *shortlist* of legal guesses, each described by a handful of numbers
(information gain, win chance, ...).  Agents learn which kind of guess is worth playing, and that
representation can score different words; held-out transfer is not established by the fixed-bank experiment.

  * fb_codes   : fully vectorised Wordle feedback (verified against core.feedback)
  * Pool       : the word pool as numpy arrays
  * WordleEnv  : simulator (candidates, turns left, rewards -1/guess, +10 win, -10 loss)
  * observe()  : builds the shortlist + features every player decides from
"""

import sys
from pathlib import Path
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import os, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MAX_TURNS = 6
K_CAND, K_PROBE = 14, 6          # shortlist = up to 14 remaining answers + 6 information-rich probe words
K = K_CAND + K_PROBE             # 20 options (so Qwen can label them A..T)
SAMPLE = 200                     # candidates used to estimate how a guess splits the remaining words
N_FEAT = 7
PHI_DIM = N_FEAT * 3 + 3         # per-action features x (1, how many words left, turns left) + 3 state terms
POW3 = 3 ** np.arange(5)


# ----------------------------------------------------------------------------- words
def load_pool(n=10000, seed=0):
    """n words: all 2,500 common answers first, then random extras from the 14,947 valid guesses."""
    rd = lambda f: [w.strip().upper() for w in Path(HERE, "data", f).read_text(encoding="utf-8").splitlines() if w.strip().isalpha() and len(w.strip()) == 5]
    answers = list(dict.fromkeys(rd("answers.txt")))
    extra = sorted(set(rd("valid_guesses.txt")) - set(answers))
    rng = np.random.default_rng(seed)
    if n <= len(answers):
        words = [str(w) for w in rng.choice(answers, n, replace=False)]
    else:
        words = answers + [str(w) for w in rng.choice(extra, min(n - len(answers), len(extra)), replace=False)]
    return sorted(words)


class Pool:
    def __init__(self, words):
        self.words = list(words)
        self.n = len(self.words)
        self.idx = {w: i for i, w in enumerate(self.words)}
        self.arr = np.array([[ord(c) - 65 for c in w] for w in self.words], dtype=np.int8)
        self.cnt = np.zeros((self.n, 26), dtype=np.int8)                       # letter counts per word
        for j in range(5):
            self.cnt[np.arange(self.n), self.arr[:, j]] += 1
        self.presence = (self.cnt > 0).astype(np.float32)                      # which letters a word contains
        self.log_n = float(np.log2(max(self.n, 2)))

    def fb(self, gi, ai):
        """Feedback codes for every (guess, answer) pair -> int array (len(gi), len(ai)); code = sum pattern_i * 3^i."""
        gi, ai = np.atleast_1d(gi), np.atleast_1d(ai)
        G, A, cntA = self.arr[gi], self.arr[ai], self.cnt[ai]
        green = (G[:, None, :] == A[None, :, :])                               # (g,a,5)
        S = (G[:, :, None] == G[:, None, :]).astype(np.int8)                   # same letter at positions i,j of the guess
        before = np.tril(np.ones((5, 5), dtype=np.int8), -1)                   # j < i
        g8 = green.astype(np.int8)
        greens_same = np.einsum("gaj,gij->gai", g8, S)                         # greens that use up this guess letter
        avail = cntA[:, G].transpose(1, 0, 2) - greens_same                    # copies of the letter left for yellows
        earlier = np.einsum("gaj,gij->gai", (1 - g8), S * before)              # earlier non-green copies in the guess
        yellow = (~green) & (earlier < avail)
        return ((green * 2 + yellow) * POW3).sum(-1).astype(np.int64)

    def pattern(self, gi, si):
        c = int(self.fb(gi, si)[0, 0])
        return tuple((c // 3 ** i) % 3 for i in range(5))


# ----------------------------------------------------------------------------- observation
class Obs:
    __slots__ = ("short", "f", "phi", "ctx")

    def __init__(self, short, f, phi, ctx):
        self.short, self.f, self.phi, self.ctx = short, f, phi, ctx


class WordleEnv:
    def __init__(self, pool, max_turns=MAX_TURNS):
        self.pool, self.max_turns = pool, max_turns
        self.reset(0)

    # --- game state
    def reset(self, secret, answers=None):
        """answers: optional array of word indices that can be the secret (default = whole pool)."""
        p = self.pool
        self.secret = int(secret)
        self.cand = np.arange(p.n) if answers is None else np.asarray(answers)
        self.cand_mask = np.zeros(p.n, dtype=bool)
        self.cand_mask[self.cand] = True
        self.used = np.zeros(p.n, dtype=bool)
        self.tried = np.zeros(26, dtype=bool)
        self.turns_left, self.done, self.won, self.ret = self.max_turns, False, False, 0
        self.guesses, self.patterns, self.left = [], [], []

    def step(self, g):
        """Play word index g. Returns (reward, done)."""
        p = self.pool
        if self.done or self.used[g]:
            raise ValueError("illegal guess")
        code = p.fb(g, self.secret)[0, 0]
        self.cand = self.cand[p.fb(g, self.cand)[0] == code]
        self.cand_mask[:] = False
        self.cand_mask[self.cand] = True
        self.used[g] = True
        self.tried[p.arr[g]] = True
        self.turns_left -= 1
        reward = -1
        if g == self.secret:
            self.done = self.won = True
            reward += 10
        elif self.turns_left == 0:
            self.done = True
            reward -= 10
        self.ret += reward
        self.guesses.append(g); self.patterns.append(tuple((int(code) // 3 ** i) % 3 for i in range(5)))
        self.left.append(len(self.cand))
        return reward, self.done

    def record(self):
        w = self.pool.words
        return dict(secret=w[self.secret], guesses=[w[g] for g in self.guesses], patterns=list(self.patterns),
                    left_after=list(self.left), won=self.won, turns=len(self.guesses), ret=self.ret)

    # --- what every player sees
    def observe(self, rng):
        p, cand, nc = self.pool, self.cand, len(self.cand)
        if nc <= 2:
            short = cand.copy()
        else:
            picked = cand if nc <= K_CAND else rng.choice(cand, K_CAND, replace=False)
            freq = p.presence[cand].mean(0)                                    # how common each letter is among remaining words
            score = p.presence @ (freq * (1 - freq))                           # letters that split the candidates ~50/50 are best
            score[self.used] = -1e9
            score[picked] = -1e9
            probes = np.argpartition(-score, K_PROBE)[:K_PROBE]
            short = np.concatenate([picked, probes[score[probes] > -1e8]])
        sample = cand if nc <= SAMPLE else rng.choice(cand, SAMPLE, replace=False)
        k, s = len(short), len(sample)
        codes = p.fb(short, sample)
        counts = np.bincount((codes + 243 * np.arange(k)[:, None]).ravel(), minlength=243 * k).reshape(k, 243)
        pr = counts / s
        ent = -(pr * np.log2(np.where(pr > 0, pr, 1.0))).sum(1)               # bits of information expected from each guess
        is_c = self.cand_mask[short].astype(np.float64)
        fresh = (p.presence[short] @ (~self.tried).astype(np.float32)) / 5.0   # share of the guess's letters not tried yet
        f = np.stack([ent / 8.0, ent / np.log2(max(min(s, 243), 2)), (pr ** 2).sum(1), pr.max(1),
                      is_c, is_c / nc, fresh], 1)
        logn, turn = np.log2(nc) / p.log_n, self.turns_left / self.max_turns
        phi = np.hstack([f, f * logn, f * turn, np.ones((k, 1)), np.full((k, 1), logn), np.full((k, 1), turn)])
        return Obs(short, f, phi, np.array([logn, turn]))


def play_game(env, agent, secret, seed=0):
    """One full game with a frozen agent; records guesses, feedback and per-decision time."""
    env.reset(secret)
    rng = np.random.default_rng(seed * 1_000_003 + int(secret))
    times, turn_times = [], []
    game_start = time.perf_counter()
    while not env.done:
        turn_start = time.perf_counter()
        obs = env.observe(rng)
        t0 = time.perf_counter()
        g = agent.act(env, obs)
        times.append(time.perf_counter() - t0)
        env.step(g)
        turn_times.append(time.perf_counter() - turn_start)
    rec = env.record()
    rec["times"] = times
    rec["end_to_end_turn_times"] = turn_times
    rec["game_seconds"] = time.perf_counter() - game_start
    return rec


class SecretStream:
    """Every word in the pool is the secret exactly once per epoch (so 10,000 games on a 10,000-word pool = every word)."""

    def __init__(self, n, seed=0):
        self.n, self.rng, self.order, self.pos = n, np.random.default_rng(seed), [], 0
        self._refill()

    def _refill(self):
        self.order, self.pos = self.rng.permutation(self.n), 0

    def __call__(self):
        if self.pos >= self.n:
            self._refill()
        self.pos += 1
        return int(self.order[self.pos - 1])
