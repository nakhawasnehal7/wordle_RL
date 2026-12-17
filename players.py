"""The three players: Entropy search, tabular Q-learning (RL), frozen Qwen (LLM)."""
import math, os, pickle, platform, random, time, warnings
from collections import Counter
import numpy as np


class EntropyPlayer:
    """Heuristic: play the guess whose feedback splits the remaining candidates most evenly.

    On big dictionaries it scores a pool (remaining candidates + strong openers) against a sample of
    candidates, so a hint takes well under a second. On the small research set it is exact.
    """
    name = "Entropy"
    OPENERS = ["SLATE", "CRANE", "TRACE", "CRATE", "SLANT", "STARE", "RAISE", "AROSE", "IRATE", "LEAST", "ADIEU", "SOARE"]
    MAX_WORK = 60000          # guesses x candidates evaluated per decision
    MAX_CANDS = 400           # sample size used to estimate entropy on large candidate sets

    @staticmethod
    def expected_entropy(sim, guess, cands):
        counts, n = Counter(sim.fb(guess, c) for c in cands), len(cands)
        return -sum(k / n * math.log2(k / n) for k in counts.values())

    def act(self, env):
        cands, legal = env.candidates, env.legal_guesses()
        if len(cands) <= 2:
            return cands[0]
        pool, sample = legal, cands
        if len(legal) * len(cands) > self.MAX_WORK:
            step = max(1, len(cands) // self.MAX_CANDS)
            sample = cands[::step][: self.MAX_CANDS]
            pool = list(dict.fromkeys([g for g in self.OPENERS if g in env.valid] + list(sample)))
            pool = [g for g in pool if env.is_valid(g)]
        cset = set(cands)
        return max(pool, key=lambda g: (self.expected_entropy(env, g, sample), g in cset))


class QLearningPlayer:
    """Tabular Q-learning. State = (remaining candidates, turns left); action = a guess word."""
    name = "Q-learning"

    def __init__(self, sim, alpha=0.5, gamma=1.0, eps_start=1.0, eps_end=0.05, seed=0):
        self.sim, self.alpha, self.gamma = sim, alpha, gamma
        self.eps_start, self.eps_end, self.seed = eps_start, eps_end, seed
        self.rng = random.Random(seed)
        self.Q, self.history, self.train_time = {}, [], None
        self.idx = {w: i for i, w in enumerate(sim.guess_list)}

    @staticmethod
    def state(env):
        return (env.candidates, env.turns_left)

    def _q(self, s):
        if s not in self.Q:
            self.Q[s] = np.zeros(len(self.sim.guess_list))
        return self.Q[s]

    def _legal(self, env):
        return [self.idx[w] for w in env.legal_guesses()]

    def train(self, episodes, log_every=1000):
        """Practice in simulated games. self.history = [(episode, mean_reward, win_rate)] per block."""
        env, t0, block_r, block_w = self.sim, time.perf_counter(), [], []
        for ep in range(episodes):
            eps = self.eps_start + (self.eps_end - self.eps_start) * min(1.0, ep / (0.8 * episodes))
            env.reset(self.rng.choice(env.answers))
            total = 0
            while not env.done:
                s, legal = self.state(env), self._legal(env)
                q = self._q(s)
                if self.rng.random() < eps:                                   # explore
                    a = self.rng.choice(legal)
                else:                                                         # exploit
                    best = max(q[i] for i in legal)
                    a = self.rng.choice([i for i in legal if q[i] == best])
                _, r, done = env.step(env.guess_list[a])
                total += r
                target = r if done else r + self.gamma * max(self._q(self.state(env))[i] for i in self._legal(env))
                q[a] += self.alpha * (target - q[a])                          # TD update
            block_r.append(total); block_w.append(env.won)
            if (ep + 1) % log_every == 0:
                self.history.append((ep + 1, float(np.mean(block_r)), float(np.mean(block_w))))
                block_r, block_w = [], []
        self.train_time, self.episodes = time.perf_counter() - t0, episodes
        return self

    def act(self, env):                                                       # frozen table, greedy
        q, legal = self._q(self.state(env)), self._legal(env)
        best = max(q[i] for i in legal)
        return env.guess_list[next(i for i in legal if q[i] == best)]

    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump({"Q": self.Q, "history": self.history, "train_time": self.train_time, "seed": self.seed}, f)

    @classmethod
    def load(cls, path, sim):
        with open(path, "rb") as f:
            d = pickle.load(f)
        p = cls(sim, seed=d["seed"])
        p.Q, p.history, p.train_time = d["Q"], d["history"], d["train_time"]
        return p


class QwenPlayer:
    """Frozen Qwen2.5-0.5B-Instruct (int8, CPU). Reads next-token scores of single-letter labels for legal guesses."""
    name = "Qwen"

    def __init__(self, sim, model_id="Qwen/Qwen2.5-0.5B-Instruct"):
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM
        self.torch = torch
        self.model_id = model_id
        self.labels = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")[:len(sim.guess_list)]
        self.word2label = dict(zip(sim.guess_list, self.labels))
        self.label2word = {l: w for w, l in self.word2label.items()}
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float32).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)                                           # frozen
        self.quantized = False
        try:
            if platform.machine().lower() in ("arm64", "aarch64"):
                torch.backends.quantized.engine = "qnnpack"
            self.model.model = torch.ao.quantization.quantize_dynamic(self.model.model, {torch.nn.Linear}, dtype=torch.qint8)
            self.quantized = True
        except Exception as e:
            warnings.warn(f"int8 quantization unavailable ({e}); using fp32")
        self.label_ids = {}
        for l in self.labels:                                                 # verify each label is ONE token
            enc = self.tok.encode(l, add_special_tokens=False)
            assert len(enc) == 1, f"label {l} is not a single token"
            self.label_ids[l] = enc[0]

    def build_prompt(self, env):
        menu = ", ".join(f"{self.word2label[w]} = {w}" for w in env.legal_guesses())
        user = ("We are playing Wordle. The secret word is one of the remaining possible answers.\n"
                f"Remaining possible answers ({len(env.candidates)}): {', '.join(env.candidates)}\n"
                f"Guesses left: {env.turns_left}\n\nLegal guesses, each with a label: {menu}\n\n"
                "Choose the single best next guess. Reply with only its label letter.")
        msgs = [{"role": "system", "content": "You are an expert Wordle player."}, {"role": "user", "content": user}]
        return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    def score_labels(self, env):
        enc = self.tok(self.build_prompt(env), return_tensors="pt")
        with self.torch.inference_mode():
            h = self.model.model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"],
                                 use_cache=False).last_hidden_state[:, -1]
            logits = self.model.lm_head(h)[0]
        return {self.word2label[w]: logits[self.label_ids[self.word2label[w]]].item() for w in env.legal_guesses()}

    def act(self, env):
        s = self.score_labels(env)
        return self.label2word[max(s, key=s.get)]
