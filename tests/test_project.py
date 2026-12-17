import itertools
import json
import pickle
import tempfile
import unittest
from unittest.mock import patch
import contextlib
import io
import runpy
import sys
from pathlib import Path

import numpy as np
from Agent10K.core import feedback, WordleSim, ANSWERS, play_game as play_primary
from Agent10K.wordle10k import Pool, WordleEnv, SecretStream, load_pool, play_game
from Agent10K.agents10k import ValueAgent, PolicyAgent, EntropyAgent, load_agent
from Agent10K.policy_gradient import gradient_check, train_ppo
from Agent10K.evaluate10k import evaluate, summarize
from experiment_io import new_run_dir, write_bundle


class ProjectChecks(unittest.TestCase):
    def test_feedback_repeated_letters(self):
        words = ["".join(x) for x in itertools.product("ABC", repeat=5)]
        pool = Pool(words)
        codes = pool.fb(np.arange(len(words)), np.arange(len(words)))
        for g, guess in enumerate(words):
            for a, answer in enumerate(words):
                self.assertEqual(codes[g, a], sum(v * 3**i for i, v in enumerate(feedback(guess, answer))))

    def test_network_gradients(self):
        self.assertLess(gradient_check(), 1e-6)

    def test_extension_roundtrip_timing_and_exports(self):
        pool = Pool(load_pool(100))
        env = WordleEnv(pool)
        with tempfile.TemporaryDirectory() as tmp:
            players = {}
            for agent in [ValueAgent(seed=0), PolicyAgent(seed=0)]:
                for _ in agent.train(env, SecretStream(pool.n, 0), 128):
                    pass
                checkpoint = Path(tmp) / (agent.short + ".pkl")
                agent.save(checkpoint, pool.n)
                loaded = load_agent(checkpoint)
                for secret in range(10):
                    before, after = play_game(env, agent, secret), play_game(env, loaded, secret)
                    self.assertEqual(before["guesses"], after["guesses"])
                    self.assertEqual(before["ret"], 10-before["turns"] if before["won"] else -16)
                    self.assertTrue(all(end >= action for end, action in zip(after["end_to_end_turn_times"], after["times"])))
                players[agent.name] = loaded
            players["Entropy"] = EntropyAgent()
            results = evaluate(env, players, list(range(20)))
            table, verdict, _ = summarize(results)
            self.assertNotIn("reliably ahead", verdict)
            self.assertIn("not a paired significance test", verdict)
            path = new_run_dir(tmp)
            other = new_run_dir(tmp)
            self.assertNotEqual(path, other)
            words = [pool.words[i] for i in range(20)]
            write_bundle(path, results, table, {"seed": 0}, players, words)
            manifest = json.loads((path / "manifest.json").read_text())
            self.assertEqual(manifest["evaluation_words"], words)
            self.assertEqual(len(json.loads((path / "games.json").read_text())), 3)
            with self.assertRaises(FileExistsError):
                write_bundle(path, results, table, {}, players, words)
            limited = evaluate(env, players, list(range(20)), {"Entropy": 5})
            limited_table, _, _ = summarize(limited)
            self.assertIn("Win rate (5 common words)", limited_table.columns)

    def test_primary_frozen_policy_roundtrip(self):
        agent = train_ppo(iterations=2, seed=0)
        weights = [x.copy() for x in agent.policy.params]
        records = [play_primary(agent, WordleSim(), word) for word in ANSWERS]
        for old, new in zip(weights, agent.policy.params):
            np.testing.assert_array_equal(old, new)
        restored = pickle.loads(pickle.dumps(agent))
        self.assertEqual(records[0]["guesses"], play_primary(restored, WordleSim(), ANSWERS[0])["guesses"])

    def test_empty_evaluation_is_rejected(self):
        with self.assertRaises(ValueError):
            summarize({})

    def test_cli_qwen_default_uses_full_evaluation_set(self):
        # Exercise CLI bookkeeping without downloading a language model.
        class StubQwen(EntropyAgent):
            name = "Stub Qwen"
            def __init__(self, pool):
                self.pool = pool
                self.quantized = False
        with tempfile.TemporaryDirectory() as tmp:
            argv = ["train_10k", "--words", "100", "--episodes", "64", "--test-words", "20",
                    "--qwen", "--results-dir", tmp]
            with patch.object(sys, "argv", argv), patch("Agent10K.agents10k.QwenAgent", StubQwen), contextlib.redirect_stdout(io.StringIO()):
                runpy.run_module("Agent10K.train_10k", run_name="__main__")
            games = json.loads(next(Path(tmp).rglob("games.json")).read_text())
            secrets = [[g["secret"] for g in gs] for gs in games.values()]
            self.assertTrue(all(words == secrets[0] for words in secrets))
            self.assertEqual(len(secrets[0]), 20)


if __name__ == "__main__":
    unittest.main()
