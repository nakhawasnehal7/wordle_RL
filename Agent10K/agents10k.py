"""Players for the 10,000-word game.

  ValueAgent   value-based RL  : Q-learning with a linear Q(s,a) = w . phi(s,a)   (semi-gradient TD)
  PolicyAgent  policy-based RL : softmax policy over the shortlist, trained with PPO (actor-critic) or REINFORCE
  EntropyAgent heuristic       : plays the guess with the highest expected information (reference line)
  QwenAgent    frozen LLM      : Qwen2.5-0.5B-Instruct ranks the shortlist; never trained

Training is written as a generator: every `tick` episodes it yields a dict of live statistics, so the
Streamlit UI can redraw while the agents learn.
"""

import sys
from pathlib import Path
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pickle, platform, time, warnings
import numpy as np
from Agent10K.wordle10k import WordleEnv, K, PHI_DIM
from Agent10K.policy_gradient import MLP, Adam, masked_softmax, entropy_grad, returns_to_go


def _stats(env, wins, turns_won, rets, n_done, extra, t_train):
    return dict(episodes=n_done, win=float(np.mean(wins)), guesses=float(np.mean(turns_won)) if turns_won else float("nan"),
                ret=float(np.mean(rets)), last_game=env.record(), train_time=t_train, **extra)


# ============================================================================ value-based
class ValueAgent:
    name = "Value-based (Q-learning)"
    short = "Value"

    def __init__(self, alpha=0.02, gamma=1.0, eps_start=0.6, eps_end=0.05, seed=0):
        self.alpha, self.gamma, self.eps_start, self.eps_end, self.seed = alpha, gamma, eps_start, eps_end, seed
        self.w = np.zeros(PHI_DIM)
        self.train_time, self.episodes = 0.0, 0

    def act(self, env, obs):                                         # frozen, greedy
        return int(obs.short[int(np.argmax(obs.phi @ self.w))])

    def save(self, path, n_words):
        """Write the trained weights to a .pkl file. n_words = pool size used in training (features depend on it)."""
        with open(path, "wb") as f:
            pickle.dump(dict(kind="value", w=self.w, n_words=n_words, alpha=self.alpha, gamma=self.gamma,
                             eps_start=self.eps_start, eps_end=self.eps_end, seed=self.seed,
                             train_time=self.train_time, episodes=self.episodes), f)

    @classmethod
    def load(cls, path):
        with open(path, "rb") as f:
            d = pickle.load(f)
        a = cls(d["alpha"], d["gamma"], d["eps_start"], d["eps_end"], d["seed"])
        a.w, a.train_time, a.episodes, a.n_words = np.asarray(d["w"]), d["train_time"], d["episodes"], d["n_words"]
        return a

    def train(self, env, secrets, episodes, tick=64):
        rng, done_eps = np.random.default_rng(self.seed), 0
        while done_eps < episodes:
            t0, wins, turns_won, rets = time.perf_counter(), [], [], []
            for _ in range(min(tick, episodes - done_eps)):
                eps = self.eps_start + (self.eps_end - self.eps_start) * min(1.0, done_eps / (0.8 * episodes))
                env.reset(secrets())
                obs = env.observe(rng)
                while not env.done:
                    q = obs.phi @ self.w
                    a = int(rng.integers(len(q))) if rng.random() < eps else int(np.argmax(q))      # explore / exploit
                    r, done = env.step(int(obs.short[a]))
                    nxt = None if done else env.observe(rng)
                    target = r if done else r + self.gamma * float((nxt.phi @ self.w).max())
                    self.w += self.alpha * float(np.clip(target - q[a], -20, 20)) * obs.phi[a]     # TD update
                    obs = nxt
                wins.append(env.won); rets.append(env.ret)
                if env.won:
                    turns_won.append(len(env.guesses))
                done_eps += 1
            self.train_time += time.perf_counter() - t0
            self.episodes = done_eps
            yield _stats(env, wins, turns_won, rets, done_eps, dict(explore=eps), self.train_time)


# ============================================================================ policy-based
class PolicyAgent:
    """pi(a|s) = softmax over the shortlist of  score(phi(s,a)),  score = small MLP shared by all actions."""
    short = "Policy"

    def __init__(self, algo="PPO", lr=3e-3, hidden=32, seed=0, clip=0.2, epochs=4, minibatches=4,
                 lam=0.95, ent_start=0.05, ent_end=0.005, reward_scale=0.1):
        self.algo, self.seed, self.name = algo, seed, f"Policy-based ({algo})"
        self.lr, self.clip, self.epochs, self.minibatches, self.lam = lr, clip, epochs, minibatches, lam
        self.ent_start, self.ent_end, self.rs = ent_start, ent_end, reward_scale
        rng = np.random.default_rng(seed)
        self.net = MLP([PHI_DIM, hidden, 1], rng, out_scale=0.1)       # actor
        self.vf = MLP([5, 16, 1], rng)                                  # critic (PPO only): V from (words left, turns left)
        self.train_time, self.episodes = 0.0, 0

    def scores(self, phi):                                              # phi (..., d) -> (...)
        return self.net.forward(phi.reshape(-1, phi.shape[-1]))[:, 0].reshape(phi.shape[:-1])

    @staticmethod
    def _ctx(c):                                                        # critic input
        c = np.asarray(c)
        return np.stack([c[:, 0], c[:, 1], c[:, 0] ** 2, c[:, 1] ** 2, c[:, 0] * c[:, 1]], 1)

    def act(self, env, obs):                                            # frozen, greedy
        return int(obs.short[int(np.argmax(self.scores(obs.phi)))])

    def save(self, path, n_words):
        """Write actor (+ critic) weights to a .pkl file. n_words = pool size used in training."""
        with open(path, "wb") as f:
            pickle.dump(dict(kind="policy", algo=self.algo, n_words=n_words, seed=self.seed, hidden=int(self.net.W[0].shape[1]),
                             lr=self.lr, clip=self.clip, epochs=self.epochs, minibatches=self.minibatches, lam=self.lam,
                             ent_start=self.ent_start, ent_end=self.ent_end, reward_scale=self.rs,
                             pi_W=self.net.W, pi_b=self.net.b, vf_W=self.vf.W, vf_b=self.vf.b,
                             train_time=self.train_time, episodes=self.episodes), f)

    @classmethod
    def load(cls, path):
        with open(path, "rb") as f:
            d = pickle.load(f)
        a = cls(d["algo"], lr=d["lr"], hidden=d["hidden"], seed=d["seed"], clip=d["clip"], epochs=d["epochs"],
                minibatches=d["minibatches"], lam=d["lam"], ent_start=d["ent_start"], ent_end=d["ent_end"],
                reward_scale=d["reward_scale"])
        a.net.W, a.net.b = [np.asarray(x) for x in d["pi_W"]], [np.asarray(x) for x in d["pi_b"]]
        a.vf.W, a.vf.b = [np.asarray(x) for x in d["vf_W"]], [np.asarray(x) for x in d["vf_b"]]
        a.train_time, a.episodes, a.n_words = d["train_time"], d["episodes"], d["n_words"]
        return a

    def _collect(self, env, secrets, rng, n):
        B = dict(phi=[], mask=[], act=[], logp=[], rew=[], ctx=[], ep=[])
        wins, turns_won, rets = [], [], []
        for e in range(n):
            env.reset(secrets())
            while not env.done:
                obs = env.observe(rng)
                sc = self.scores(obs.phi)
                p = np.exp(sc - sc.max()); p /= p.sum()
                a = int(rng.choice(len(p), p=p))
                phi, mask = np.zeros((K, PHI_DIM)), np.zeros(K, dtype=bool)
                phi[:len(p)], mask[:len(p)] = obs.phi, True
                r, _ = env.step(int(obs.short[a]))
                B["phi"].append(phi); B["mask"].append(mask); B["act"].append(a); B["logp"].append(np.log(p[a] + 1e-12))
                B["rew"].append(r * self.rs); B["ctx"].append(obs.ctx); B["ep"].append(e)
            wins.append(env.won); rets.append(env.ret)
            if env.won:
                turns_won.append(len(env.guesses))
        return {k: np.asarray(v) for k, v in B.items()}, wins, turns_won, rets

    def _update(self, B, ent_c, rng, pi_opt, vf_opt):
        X, M, A, LP0, R, EP = B["phi"], B["mask"], B["act"], B["logp"], B["rew"], B["ep"]
        N = len(A)
        episodes = [np.where(EP == e)[0] for e in np.unique(EP)]

        def dlogits_for(idx, adv, weight):                               # gradient of the policy loss w.r.t. the logits
            n = len(idx)
            p = masked_softmax(self.scores(X[idx]), M[idx])
            onehot = np.zeros_like(p); onehot[np.arange(n), A[idx]] = 1
            return p, onehot, (-(adv * weight)[:, None] * (onehot - p) + ent_c * entropy_grad(p)) / n

        def backprop(dl):                                                # network cache still holds the forward pass of idx
            pi_opt.step(self.net.backward(dl.reshape(-1, 1)))

        if self.algo == "REINFORCE":                                     # grad J = E[(G_t - baseline) grad log pi]
            G = np.zeros(N)
            for ix in episodes:
                G[ix] = returns_to_go(R[ix])
            adv = (G - G.mean()) / (G.std() + 1e-8)
            idx = np.arange(N)
            _, _, dl = dlogits_for(idx, adv, np.ones(N))
            backprop(dl)
            return
        # ---- PPO: GAE advantages from the critic, then several clipped updates
        ctx = self._ctx(B["ctx"])
        V = self.vf.forward(ctx)[:, 0]
        ADV, RET = np.zeros(N), np.zeros(N)
        for ix in episodes:
            v = V[ix]; vn = np.append(v[1:], 0.0)
            delta = R[ix] + vn - v
            g, adv = 0.0, np.zeros(len(ix))
            for t in reversed(range(len(ix))):
                g = delta[t] + self.lam * g; adv[t] = g
            ADV[ix], RET[ix] = adv, adv + v
        ADV = (ADV - ADV.mean()) / (ADV.std() + 1e-8)
        for _ in range(self.epochs):
            for mb in np.array_split(rng.permutation(N), self.minibatches):
                p = masked_softmax(self.scores(X[mb]), M[mb])
                ratio = np.exp(np.log(p[np.arange(len(mb)), A[mb]] + 1e-12) - LP0[mb])
                a = ADV[mb]
                live = ~(((a > 0) & (ratio > 1 + self.clip)) | ((a < 0) & (ratio < 1 - self.clip)))
                _, _, dl = dlogits_for(mb, a, ratio * live)
                backprop(dl)
                v = self.vf.forward(ctx[mb])[:, 0]
                vf_opt.step(self.vf.backward((0.5 * (v - RET[mb]) / len(mb))[:, None]))

    def train(self, env, secrets, episodes, tick=64):
        rng = np.random.default_rng(self.seed)
        pi_opt, vf_opt = Adam(self.net.params, self.lr), Adam(self.vf.params, self.lr)
        iters, done_eps = int(np.ceil(episodes / tick)), 0
        for it in range(iters):
            t0 = time.perf_counter()
            ent_c = self.ent_start + (self.ent_end - self.ent_start) * it / max(1, iters - 1)
            B, wins, turns_won, rets = self._collect(env, secrets, rng, min(tick, episodes - done_eps))
            self._update(B, ent_c, rng, pi_opt, vf_opt)
            done_eps += len(wins)
            self.train_time += time.perf_counter() - t0
            self.episodes = done_eps
            yield _stats(env, wins, turns_won, rets, done_eps, dict(explore=ent_c), self.train_time)


# ============================================================================ references
class EntropyAgent:
    name, short, train_time, episodes = "Entropy search (reference)", "Entropy", 0.0, 0

    def act(self, env, obs):
        return int(obs.short[int(np.argmax(obs.f[:, 0] * 8 + 0.3 * obs.f[:, 4]))])


class QwenAgent:
    """Frozen Qwen2.5-0.5B-Instruct (int8, CPU). Reads next-token scores of single-letter labels for the shortlist."""
    name, short, train_time, episodes = "Qwen2.5-0.5B (frozen)", "Qwen", 0.0, 0
    LABELS = list("ABCDEFGHIJKLMNOPQRST")

    def __init__(self, pool, model_id="Qwen/Qwen2.5-0.5B-Instruct"):
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM
        self.torch, self.pool = torch, pool
        self.model_id = model_id
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float32).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)                                          # frozen
        self.quantized = False
        try:
            if platform.machine().lower() in ("arm64", "aarch64"):
                torch.backends.quantized.engine = "qnnpack"
            self.model.model = torch.ao.quantization.quantize_dynamic(self.model.model, {torch.nn.Linear}, dtype=torch.qint8)
            self.quantized = True
        except Exception as e:
            warnings.warn(f"int8 quantization unavailable ({e}); using fp32")
        self.label_ids = []
        for l in self.LABELS:                                                # verify each label is ONE token
            enc = self.tok.encode(l, add_special_tokens=False)
            assert len(enc) == 1, f"label {l} is not a single token"
            self.label_ids.append(enc[0])

    @staticmethod
    def user_message(pool, env, obs):
        """The text Qwen is shown (no model needed, so the UI can preview it)."""
        w = pool.words
        sym = {2: "GREEN", 1: "YELLOW", 0: "GRAY"}
        hist = "\n".join(f"{w[g]}: " + " ".join(f"{c}={sym[p]}" for c, p in zip(w[g], pat))
                         for g, pat in zip(env.guesses, env.patterns)) or "(no guesses yet)"
        n = len(env.cand)
        remaining = (f"Remaining possible answers ({n}): " + ", ".join(w[i] for i in env.cand)) if n <= 15 \
            else f"Remaining possible answers: {n} words"
        menu = ", ".join(f"{QwenAgent.LABELS[i]} = {w[g]}" for i, g in enumerate(obs.short))
        return (f"We are playing Wordle. Guesses so far:\n{hist}\n{remaining}\nGuesses left: {env.turns_left}\n\n"
                f"Legal guesses, each with a label: {menu}\n\nChoose the single best next guess. Reply with only its label letter.")

    def build_prompt(self, env, obs):
        msgs = [{"role": "system", "content": "You are an expert Wordle player."},
                {"role": "user", "content": self.user_message(self.pool, env, obs)}]
        return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    def label_scores(self, env, obs):
        """Next-token score (logit) of each option's label letter. One forward pass, weights frozen."""
        enc = self.tok(self.build_prompt(env, obs), return_tensors="pt")
        with self.torch.inference_mode():
            h = self.model.model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], use_cache=False).last_hidden_state[:, -1]
            logits = self.model.lm_head(h)[0]
        return np.array([logits[self.label_ids[i]].item() for i in range(len(obs.short))])

    def act(self, env, obs):
        return int(obs.short[int(np.argmax(self.label_scores(env, obs)))])


def load_agent(path):
    """Load any saved agent (value-based or policy-based) from a .pkl file."""
    with open(path, "rb") as f:
        kind = pickle.load(f)["kind"]
    return (ValueAgent if kind == "value" else PolicyAgent).load(path)
