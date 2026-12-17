"""Policy-based RL for Wordle: a neural-network policy pi(a|s) trained with REINFORCE and PPO.

Pure NumPy (no PyTorch needed): a small MLP with hand-written backprop and Adam, so every gradient is visible.

  state  -> 52 numbers: [which answers are still possible (20) | which guesses were used (26) | turns used (6)]
  policy -> 26 probabilities, one per legal guess (already-used guesses are masked out)
  critic -> V(s), only for PPO (baseline for the advantage)
"""

import sys
from pathlib import Path
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import time
import numpy as np
from Agent10K.core import WordleSim


# ----------------------------------------------------------------- state encoding / masking
class StateEncoder:
    def __init__(self, sim):
        self.a_idx = {a: i for i, a in enumerate(sim.answers)}
        self.g_idx = {g: i for i, g in enumerate(sim.guess_list)}
        self.nA, self.nG, self.nT = len(sim.answers), len(sim.guess_list), sim.max_turns
        self.dim = self.nA + self.nG + self.nT
        self.guesses = sim.guess_list

    def obs(self, env):
        x = np.zeros(self.dim)
        for c in env.candidates:
            x[self.a_idx[c]] = 1.0                                     # candidate still possible
        for w in env.used:
            x[self.nA + self.g_idx[w]] = 1.0                           # guess already used
        x[self.nA + self.nG + (env.max_turns - env.turns_left)] = 1.0  # one-hot: turns used so far
        return x

    def mask(self, env):
        m = np.zeros(self.nG, dtype=bool)
        for w in env.legal_guesses():
            m[self.g_idx[w]] = True
        return m


# ----------------------------------------------------------------- tiny neural network
class MLP:
    """tanh MLP with manual backprop. forward() caches activations that backward() consumes."""

    def __init__(self, sizes, rng, out_scale=1.0):
        self.W = [rng.normal(0, 1 / np.sqrt(i), (i, o)) for i, o in zip(sizes[:-1], sizes[1:])]
        self.W[-1] *= out_scale                                        # small last layer -> near-uniform start
        self.b = [np.zeros(o) for o in sizes[1:]]

    def forward(self, X):
        h, self.cache = X, [X]
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            z = h @ W + b
            h = np.tanh(z) if i < len(self.W) - 1 else z
            self.cache.append(h)
        return h

    def backward(self, dout):
        grads = []
        for i in reversed(range(len(self.W))):
            grads += [dout.sum(0), self.cache[i].T @ dout]             # (db, dW), reversed below
            if i > 0:
                dout = (dout @ self.W[i].T) * (1 - self.cache[i] ** 2)
        gb, gW = grads[0::2][::-1], grads[1::2][::-1]
        return [g for pair in zip(gW, gb) for g in pair]

    @property
    def params(self):
        return [p for pair in zip(self.W, self.b) for p in pair]


class Adam:
    def __init__(self, params, lr=3e-3, b1=0.9, b2=0.999, eps=1e-8):
        self.params, self.lr, self.b1, self.b2, self.eps, self.t = params, lr, b1, b2, eps, 0
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]

    def step(self, grads, max_norm=5.0):
        norm = np.sqrt(sum((g ** 2).sum() for g in grads))
        grads = [g * min(1.0, max_norm / (norm + 1e-8)) for g in grads]   # gradient clipping
        self.t += 1
        for p, g, m, v in zip(self.params, grads, self.m, self.v):
            m *= self.b1; m += (1 - self.b1) * g
            v *= self.b2; v += (1 - self.b2) * g * g
            p -= self.lr * (m / (1 - self.b1 ** self.t)) / (np.sqrt(v / (1 - self.b2 ** self.t)) + self.eps)


def masked_softmax(logits, mask):
    z = np.where(mask, logits, -1e9)
    z = z - z.max(-1, keepdims=True)
    e = np.exp(z) * mask
    return e / e.sum(-1, keepdims=True)


def entropy_grad(p):
    """d(-H)/d logits (so adding c * this to the loss = entropy BONUS of weight c)."""
    logp = np.log(p + 1e-12)
    H = -(p * logp).sum(-1, keepdims=True)
    return p * (logp + H)


# ----------------------------------------------------------------- the player (frozen policy at test time)
class PolicyPlayer:
    def __init__(self, name, policy, enc, seed=0):
        self.name, self.policy, self.enc = name, policy, enc
        self.history, self.train_time, self.episodes = [], None, 0

    def act(self, env):                                                # greedy, frozen policy
        p = masked_softmax(self.policy.forward(self.enc.obs(env)[None]), self.enc.mask(env)[None])[0]
        return self.enc.guesses[int(p.argmax())]


# ----------------------------------------------------------------- experience collection
def collect(policy, enc, sim, rng, n_episodes, reward_scale):
    """Play n_episodes with the CURRENT stochastic policy. Returns per-episode lists + stats."""
    eps, wins, rets = [], [], []
    for _ in range(n_episodes):
        sim.reset(rng.choice(sim.answers))
        ep = dict(obs=[], mask=[], act=[], logp=[], rew=[])
        while not sim.done:
            x, m = enc.obs(sim), enc.mask(sim)
            p = masked_softmax(policy.forward(x[None]), m[None])[0]
            a = int(rng.choice(len(p), p=p))
            _, r, _ = sim.step(enc.guesses[a])
            ep["obs"].append(x); ep["mask"].append(m); ep["act"].append(a)
            ep["logp"].append(np.log(p[a] + 1e-12)); ep["rew"].append(r * reward_scale)
        eps.append(ep); wins.append(sim.won); rets.append(sum(ep["rew"]) / reward_scale)
    return eps, float(np.mean(wins)), float(np.mean(rets))


def flat(eps, key):
    return np.concatenate([np.asarray(e[key]) for e in eps])


def returns_to_go(rew, gamma=1.0):
    out, g = np.zeros(len(rew)), 0.0
    for t in reversed(range(len(rew))):
        g = rew[t] + gamma * g
        out[t] = g
    return out


# ----------------------------------------------------------------- 1) REINFORCE
def train_reinforce(iterations=600, episodes_per_iter=64, lr=3e-3, ent_start=0.05, ent_end=0.005,
                    hidden=128, seed=0, reward_scale=0.1, log=None):
    """Vanilla policy gradient: grad J = E[ (G_t - baseline) * grad log pi(a|s) ].
    Baseline = batch mean of returns (variance reduction); advantages are normalised."""
    rng, sim = np.random.default_rng(seed), WordleSim()
    enc = StateEncoder(sim)
    pi = MLP([enc.dim, hidden, hidden, enc.nG], rng, out_scale=0.01)
    opt, player, t0 = Adam(pi.params, lr), None, time.perf_counter()
    player = PolicyPlayer("REINFORCE", pi, enc)
    for it in range(iterations):
        ent_c = ent_start + (ent_end - ent_start) * it / max(1, iterations - 1)   # anneal entropy bonus DOWN
        eps, win, ret = collect(pi, enc, sim, rng, episodes_per_iter, reward_scale)
        X, M, A = flat(eps, "obs"), flat(eps, "mask"), flat(eps, "act")
        G = np.concatenate([returns_to_go(e["rew"]) for e in eps])
        adv = (G - G.mean()) / (G.std() + 1e-8)                                   # baseline + normalise
        p = masked_softmax(pi.forward(X), M)
        onehot = np.zeros_like(p); onehot[np.arange(len(A)), A] = 1
        dlogits = (-adv[:, None] * (onehot - p) + ent_c * entropy_grad(p)) / len(A)
        opt.step(pi.backward(dlogits))
        player.history.append(((it + 1) * episodes_per_iter, ret, win))
        if log and (it + 1) % log == 0:
            print(f"[REINFORCE] iter {it+1:4d}  win {win:.0%}  mean return {ret:6.2f}")
    player.train_time, player.episodes = time.perf_counter() - t0, iterations * episodes_per_iter
    return player


# ----------------------------------------------------------------- 2) PPO (actor-critic, clipped objective)
def train_ppo(iterations=300, episodes_per_iter=64, epochs=4, minibatches=4, clip=0.2, lr=3e-3, vf_lr=3e-3,
              gamma=1.0, lam=0.95, vf_coef=0.5, ent_start=0.05, ent_end=0.005, hidden=128, seed=0,
              reward_scale=0.1, log=None):
    """Actor = policy network pi(a|s); critic = value network V(s).
    1) roll out the policy  2) GAE advantages from the critic  3) several epochs of clipped-ratio updates."""
    rng, sim = np.random.default_rng(seed), WordleSim()
    enc = StateEncoder(sim)
    pi = MLP([enc.dim, hidden, hidden, enc.nG], rng, out_scale=0.01)
    vf = MLP([enc.dim, hidden, hidden, 1], rng)
    pi_opt, vf_opt = Adam(pi.params, lr), Adam(vf.params, vf_lr)
    player, t0 = PolicyPlayer("PPO", pi, enc), time.perf_counter()
    for it in range(iterations):
        ent_c = ent_start + (ent_end - ent_start) * it / max(1, iterations - 1)
        eps, win, ret = collect(pi, enc, sim, rng, episodes_per_iter, reward_scale)
        # --- GAE: delta_t = r_t + gamma V(s_t+1) - V(s_t);  A_t = sum (gamma*lam)^k delta_t+k
        advs, rets = [], []
        for e in eps:
            v = vf.forward(np.asarray(e["obs"]))[:, 0]
            v_next = np.append(v[1:], 0.0)                                         # terminal value = 0
            delta = np.asarray(e["rew"]) + gamma * v_next - v
            adv = np.zeros_like(delta); g = 0.0
            for t in reversed(range(len(delta))):
                g = delta[t] + gamma * lam * g
                adv[t] = g
            advs.append(adv); rets.append(adv + v)
        X, M, A, LP0 = flat(eps, "obs"), flat(eps, "mask"), flat(eps, "act"), flat(eps, "logp")
        ADV, RET = np.concatenate(advs), np.concatenate(rets)
        ADV = (ADV - ADV.mean()) / (ADV.std() + 1e-8)
        N = len(A)
        for _ in range(epochs):
            for mb in np.array_split(rng.permutation(N), minibatches):
                n, p = len(mb), masked_softmax(pi.forward(X[mb]), M[mb])
                logp = np.log(p[np.arange(n), A[mb]] + 1e-12)
                ratio = np.exp(logp - LP0[mb])                                     # rho(theta) = pi_new / pi_old
                a = ADV[mb]
                live = ~(((a > 0) & (ratio > 1 + clip)) | ((a < 0) & (ratio < 1 - clip)))   # outside clip -> zero grad
                onehot = np.zeros_like(p); onehot[np.arange(n), A[mb]] = 1
                dlogits = (-(a * ratio * live)[:, None] * (onehot - p) + ent_c * entropy_grad(p)) / n
                pi_opt.step(pi.backward(dlogits))
                v = vf.forward(X[mb])[:, 0]                                        # critic: regress V(s) -> returns
                vf_opt.step(vf.backward((vf_coef * (v - RET[mb]) / n)[:, None]))
        player.history.append(((it + 1) * episodes_per_iter, ret, win))
        if log and (it + 1) % log == 0:
            print(f"[PPO]       iter {it+1:4d}  win {win:.0%}  mean return {ret:6.2f}")
    player.train_time, player.episodes = time.perf_counter() - t0, iterations * episodes_per_iter
    return player


# ----------------------------------------------------------------- sanity check: backprop vs numerical gradient
def gradient_check(seed=0):
    rng = np.random.default_rng(seed)
    net, X = MLP([6, 5, 4], rng), rng.normal(size=(3, 6))
    w = rng.normal(size=(3, 4))
    loss = lambda: (net.forward(X) * w).sum()
    net.forward(X); grads = net.backward(w)
    worst = 0.0
    for p, g in zip(net.params, grads):
        for idx in np.ndindex(*p.shape):
            old = p[idx]; p[idx] = old + 1e-5; lp = loss(); p[idx] = old - 1e-5; lm = loss(); p[idx] = old
            worst = max(worst, abs((lp - lm) / 2e-5 - g[idx]))
    return worst        # should be ~1e-9


if __name__ == "__main__":
    print("max |backprop - numerical gradient| =", gradient_check())
