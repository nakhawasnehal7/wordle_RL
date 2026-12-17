"""Wordle game engine: words, feedback, simulator, game loop."""

import sys
from pathlib import Path
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import os, time
from collections import Counter

ANSWERS = [
    "LIGHT", "NIGHT", "RIGHT", "SIGHT", "FIGHT", "MIGHT", "TIGHT", "EIGHT",   # -IGHT family
    "BOUND", "FOUND", "HOUND", "POUND", "ROUND", "SOUND",                      # -OUND family
    "BATCH", "CATCH", "HATCH", "MATCH", "PATCH", "WATCH",                      # -ATCH family
]
PROBES = ["PRISM", "BLOWN", "CRAFT", "MONTH", "FLASH", "WEIRD"]  # legal guesses that are never the answer
MAX_TURNS = 6


def feedback(guess, answer):
    """2 = right place, 1 = elsewhere in word, 0 = absent (handles repeated letters)."""
    res, pool = [0] * 5, Counter()
    for i, (g, a) in enumerate(zip(guess, answer)):
        if g == a:
            res[i] = 2
        else:
            pool[a] += 1
    for i, g in enumerate(guess):
        if res[i] == 0 and pool[g] > 0:
            res[i] = 1
            pool[g] -= 1
    return tuple(res)


def load_dictionary():
    """Big word lists bundled in data/: (common answers, all valid guesses). Falls back to the small set if missing."""
    d = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
    try:
        rd = lambda f: [w.strip().upper() for w in Path(d, f).read_text(encoding="utf-8").splitlines() if len(w.strip()) == 5]
        answers, valid = rd("answers.txt"), rd("valid_guesses.txt")
        return answers, sorted(set(valid) | set(answers))
    except OSError:
        return list(ANSWERS), sorted(set(ANSWERS + PROBES))


class WordleSim:
    """Supplies remaining candidates, legal guesses and turns left to every player.

    Research setup (default): 20 answers + 6 probes, a word may be used once.
    Classic setup (classic_sim): ~2,500 common answers, ~15,000 valid guesses, repeats allowed like real Wordle.
    """

    def __init__(self, answers=ANSWERS, probes=PROBES, max_turns=MAX_TURNS, extra_valid=(), allow_repeats=False):
        self.answers = list(answers)
        self.guess_list = list(dict.fromkeys(self.answers + list(probes) + list(extra_valid)))
        self.valid = set(self.guess_list)
        self.max_turns, self.allow_repeats = max_turns, allow_repeats
        self._fb = {}
        if len(self.guess_list) * len(self.answers) <= 5000:           # small set -> precompute (fast Q-learning)
            self._fb = {(g, a): feedback(g, a) for g in self.guess_list for a in self.answers}
        self.reset(self.answers[0])

    def fb(self, guess, answer):
        key = (guess, answer)
        if key not in self._fb:
            self._fb[key] = feedback(guess, answer)
        return self._fb[key]

    def reset(self, secret):
        self.secret, self.candidates = secret, tuple(self.answers)
        self.turns_left, self.used = self.max_turns, set()
        self.done = self.won = False
        return self.candidates, self.turns_left

    def legal_guesses(self):
        return list(self.guess_list) if self.allow_repeats else [w for w in self.guess_list if w not in self.used]

    def is_valid(self, word):
        return word in self.valid and (self.allow_repeats or word not in self.used)

    def step(self, guess):
        """Returns (pattern, reward, done). Reward: -1 per guess, +10 win, -10 loss."""
        if self.done or not self.is_valid(guess):
            raise ValueError(f"illegal guess {guess!r}")
        self.used.add(guess)
        self.turns_left -= 1
        pattern = self.fb(guess, self.secret)
        self.candidates = tuple(c for c in self.candidates if self.fb(guess, c) == pattern)
        reward = -1
        if guess == self.secret:
            self.done = self.won = True
            reward += 10
        elif self.turns_left == 0:
            self.done = True
            reward -= 10
        return pattern, reward, self.done


def classic_sim():
    """Realistic Wordle: type any valid 5-letter word; secret drawn from common words."""
    answers, valid = load_dictionary()
    return WordleSim(answers, probes=[], extra_valid=valid, allow_repeats=True)


def play_game(player, sim, secret):
    """Play one full game; records guesses, feedback, candidates left and per-guess decision time."""
    sim.reset(secret)
    rec = dict(secret=secret, guesses=[], patterns=[], left_after=[], times=[], end_to_end_turn_times=[], ret=0)
    game_start = time.perf_counter()
    while not sim.done:
        t0 = time.perf_counter()
        guess = player.act(sim)
        rec["times"].append(time.perf_counter() - t0)
        pattern, reward, _ = sim.step(guess)
        rec["ret"] += reward
        rec["end_to_end_turn_times"].append(time.perf_counter() - t0)
        rec["guesses"].append(guess); rec["patterns"].append(pattern); rec["left_after"].append(len(sim.candidates))
    rec["won"], rec["turns"] = sim.won, len(rec["guesses"])
    rec["game_seconds"] = time.perf_counter() - game_start
    return rec
