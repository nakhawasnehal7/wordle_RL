"""Streamlit app: train Value-based RL vs Policy-based RL on a 10,000-word Wordle, watch it live, compare with frozen Qwen.

    streamlit run app_10k.py
"""

import sys
from pathlib import Path
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import inspect, os, random, time
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from Agent10K.wordle10k import Pool, WordleEnv, SecretStream, load_pool, play_game
from Agent10K.agents10k import ValueAgent, PolicyAgent, EntropyAgent, QwenAgent
from Agent10K.evaluate10k import evaluate, summarize
from experiment_io import new_run_dir, write_bundle

st.set_page_config(page_title="Wordle 10K: Value vs Policy vs Qwen", page_icon="🟩", layout="wide")
COL = {2: "#6aaa64", 1: "#c9b458", 0: "#787c7e"}
COLORS = {"value": "#e07b39", "policy": "#2a9d5c"}


# ----------------------------------------------------------------------------- helpers
def tiles(word, pat):
    return "".join(f"<span style='display:inline-block;width:34px;height:34px;line-height:34px;text-align:center;margin:2px;"
                   f"background:{COL[p]};color:#fff;font:bold 18px monospace;border-radius:4px'>{c}</span>" for c, p in zip(word, pat))


def game_card(title, rec):
    status = (f"<b style='color:#2e7d32'>Solved in {rec['turns']}</b>" if rec["won"] else "<b style='color:#c62828'>Not solved</b>")
    body = "".join(f"<div style='margin:4px 0'>{tiles(g, p)}<span style='font:11px sans-serif;opacity:.7;margin-left:6px'>"
                   f"{n:,} left</span></div>" for g, p, n in zip(rec["guesses"], rec["patterns"], rec["left_after"]))
    return (f"<div style='flex:1;min-width:230px;padding:10px;border:1px solid #8884;border-radius:8px'>"
            f"<div style='font:bold 14px sans-serif'>{title}</div>"
            f"<div style='font:12px sans-serif;margin-bottom:4px'>secret <code>{rec['secret']}</code> · {status}</div>{body}</div>")


@st.cache_resource(show_spinner="Building the word pool…")
def get_pool(n):
    return Pool(load_pool(n))


@st.cache_resource(show_spinner="Building the classic dictionary…")
def get_classic():
    """Real-Wordle setting: 14,947 accepted guesses, secret drawn from the 2,500 common answers."""
    rd = lambda f: [w.strip().upper() for w in open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", f)) if len(w.strip()) == 5]
    answers = rd("answers.txt")
    pool = Pool(sorted(set(rd("valid_guesses.txt")) | set(answers)))
    return pool, np.array([pool.idx[w] for w in answers])


@st.cache_resource(show_spinner="Loading Qwen (first time downloads ~1 GB)…")
def load_qwen(key):
    """key = pool size (int) or "classic". Qwen is frozen: loading it does no training."""
    return QwenAgent(get_classic()[0] if key == "classic" else get_pool(key))


def empty_tiles():
    return "".join("<span style='display:inline-block;width:34px;height:34px;margin:2px;border:2px solid #8886;"
                   "border-radius:4px;box-sizing:border-box'></span>" for _ in range(5))


def keyboard(rows):
    best = {}
    for w, p in rows:
        for ch, v in zip(w, p):
            best[ch] = max(best.get(ch, -1), v)
    out = ""
    for line in ("QWERTYUIOP", "ASDFGHJKL", "ZXCVBNM"):
        keys = "".join(f"<span style='display:inline-block;min-width:30px;padding:8px 0;margin:2px;text-align:center;border-radius:5px;"
                       f"font:bold 14px sans-serif;background:{COL[best[k]] if k in best else '#d3d6da'};"
                       f"color:{'#fff' if k in best else '#222'}'>{k}</span>" for k in line)
        out += f"<div style='text-align:center'>{keys}</div>"
    return out


def smooth(xs, w=10):
    return pd.Series(xs).rolling(w, min_periods=1).mean().tolist()


# ----------------------------------------------------------------------------- sidebar
st.sidebar.header("Training setup")
n_words = st.sidebar.slider("Word pool size", 1000, 10000, 10000, step=500,
                            help="Every word in the pool is a possible secret AND a legal guess.")
episodes = st.sidebar.slider("Training games (episodes)", 1000, 30000, 10000, step=1000,
                             help="10,000 games on a 10,000-word pool = every word is the secret once.")
seed = st.sidebar.number_input("Random seed", 0, 999, 0)
st.sidebar.subheader("Value-based: Q-learning")
alpha = st.sidebar.slider("Learning rate α", 0.005, 0.1, 0.02, step=0.005)
eps0 = st.sidebar.slider("Start exploration ε", 0.1, 1.0, 0.6, step=0.05)
st.sidebar.subheader("Policy-based")
algo = st.sidebar.selectbox("Algorithm", ["PPO", "REINFORCE"])
lr = st.sidebar.select_slider("Learning rate", [1e-3, 2e-3, 3e-3, 5e-3, 1e-2], value=3e-3)
st.sidebar.caption("Qwen is frozen: it is never trained, only evaluated (see the Comparison tab).")

st.title("🟩 Wordle on 10,000 words: Value-based RL vs Policy-based RL vs frozen Qwen")
tab_play, tab_train, tab_cmp, tab_replay, tab_qwen = st.tabs(
    ["🎮 Play the game", "🏋️ Live training", "📊 Comparison", "🎬 Side-by-side replay", "🤖 How Qwen works"])


# ----------------------------------------------------------------------------- live dashboard
def dashboard(ph, agents, hist, last, total):
    """Redraw every live element. Called once per training tick, and once more when the page is reloaded."""
    done = min((h[-1]["episodes"] for h in hist.values() if h), default=0)
    ph["prog"].progress(min(1.0, done / total))
    for i, (k, ag) in enumerate(agents.items()):
        h = hist[k]
        if not h:
            continue
        s, w = h[-1], 10
        rate = s["episodes"] / max(s["train_time"], 1e-9)
        with ph["m"][i].container():
            st.markdown(f"**{'🟧' if k == 'value' else '🟩'} {ag.name}**")
            a, b, c, d = st.columns(4)
            a.metric("Games played", f"{s['episodes']:,}")
            b.metric(f"Win rate (last {w*64})", f"{100*np.mean([x['win'] for x in h[-w:]]):.1f}%")
            c.metric("Avg guesses (wins)", f"{np.nanmean([x['guesses'] for x in h[-w:]]):.2f}")
            d.metric("Avg return", f"{np.mean([x['ret'] for x in h[-w:]]):.2f}")
            st.caption(f"{'exploration ε' if k == 'value' else 'entropy bonus'} = {s['explore']:.3f} · "
                       f"{rate:,.0f} games/s · trained for {s['train_time']:.0f}s · ETA {(total - s['episodes']) / max(rate, 1e-9):.0f}s")
    names = {"value": "Value-based", "policy": f"Policy ({algo_of(agents)})"}
    for j, (key, title) in enumerate([("win", "Win rate % (rolling)"), ("guesses", "Avg guesses on wins (rolling)"), ("ret", "Avg return (rolling)")]):
        n = min(len(h) for h in hist.values())
        if n == 0:
            continue
        df = pd.DataFrame({names[k]: smooth([x[key] * (100 if key == "win" else 1) for x in hist[k][:n]]) for k in agents},
                          index=[x["episodes"] for x in hist[next(iter(agents))][:n]])
        with ph["c"][j].container():
            st.caption(title)
            st.line_chart(df, height=220, color=[COLORS[k] for k in agents])
    if last:
        ph["games"].markdown("<div style='display:flex;gap:10px;flex-wrap:wrap'>" +
                             "".join(game_card(agents[k].name, last[k]) for k in agents if k in last) + "</div>", unsafe_allow_html=True)


def algo_of(agents):
    return agents["policy"].algo


with tab_train:
    b1, b2, _ = st.columns([1, 1, 4])
    start = b1.button("▶ Start training", type="primary")
    b2.button("⏹ Stop", help="Stops the run; the partly trained agents stay available in the other tabs.")
    st.caption("Stay on this tab while training: switching tabs or touching a widget interrupts the run.")
    ph = dict(prog=st.progress(0.0))
    status = st.empty()
    mc = st.columns(2)
    ph["m"] = [mc[0].empty(), mc[1].empty()]
    st.markdown("##### Live learning curves (both agents see the same secret words in the same order)")
    cc = st.columns(3)
    ph["c"] = [c.empty() for c in cc]
    st.markdown("##### Latest training game")
    ph["games"] = st.empty()

    if start:
        pool = get_pool(n_words)
        env = WordleEnv(pool)
        agents = {"value": ValueAgent(alpha=alpha, eps_start=eps0, seed=seed), "policy": PolicyAgent(algo, lr=lr, seed=seed)}
        gens = {k: a.train(env, SecretStream(pool.n, seed), episodes) for k, a in agents.items()}
        hist, last = {k: [] for k in agents}, {}
        st.session_state.update(agents=agents, hist=hist, last=last, pool_n=n_words, total=episodes, finished=False)
        t0, active = time.time(), list(gens)
        status.info(f"Training on a pool of {pool.n:,} words · {episodes:,} games per agent…")
        while active:
            for k in list(active):
                try:
                    s = next(gens[k])
                except StopIteration:
                    active.remove(k)
                    continue
                last[k] = s.pop("last_game")
                hist[k].append(s)
            dashboard(ph, agents, hist, last, episodes)
        st.session_state.finished = True
        status.success(f"Done in {time.time() - t0:.0f}s. Open the **Comparison** tab to evaluate and see which technique is better.")
    elif "hist" in st.session_state:
        done = min((h[-1]["episodes"] for h in st.session_state.hist.values() if h), default=0)
        total = st.session_state.total
        (status.success if done >= total else status.warning)(
            f"Last run: {done:,} / {total:,} games per agent" + ("" if done >= total else " (stopped early)"))
        if done:
            dashboard(ph, st.session_state.agents, st.session_state.hist, st.session_state.last, total)
    else:
        status.info("Press **Start training**. Both RL agents learn in parallel and the charts update live.")


# ----------------------------------------------------------------------------- comparison
with tab_cmp:
    if "agents" not in st.session_state:
        st.info("Train the agents first (Live training tab).")
    else:
        ag, pool_n = st.session_state.agents, st.session_state.pool_n
        pool = get_pool(pool_n)
        c1, c2, c3 = st.columns(3)
        n_test = c1.slider("Test words (random from the pool)", 100, 2000, 500, step=100)
        use_ent = c2.checkbox("Include Entropy-search reference", True)
        use_qwen = c3.checkbox("Include frozen Qwen (needs torch + transformers)", False)
        q_n = st.slider("Words Qwen plays (full comparison uses all test words)", 10, n_test, n_test, step=10) if use_qwen else 0
        if use_qwen and q_n < n_test:
            st.warning("Qwen uses a smaller subset; paired metrics use only puzzles tested by every player.")

        if st.button("Run evaluation", type="primary"):
            players = {ag["value"].name: ag["value"], ag["policy"].name: ag["policy"]}
            if use_ent:
                e = EntropyAgent(); players[e.name] = e
            limits = {}
            if use_qwen:
                try:
                    q = load_qwen(pool_n)
                    players = {q.name: q, **players}; limits[q.name] = q_n
                    st.session_state.qwen = q
                except Exception as ex:
                    st.error(f"Qwen unavailable ({type(ex).__name__}: {ex}). Evaluating the other players only.")
            words = [int(i) for i in np.random.default_rng(123).choice(pool.n, min(n_test, pool.n), replace=False)]
            bar = st.progress(0.0, "Playing…")
            res = evaluate(WordleEnv(pool), players, words, limits, progress=lambda f, m: bar.progress(f, m))
            bar.empty()
            table, verdict, det = summarize(res, {ag[k].name: ag[k].train_time for k in ag})
            run_dir = new_run_dir("results", "dashboard")
            settings = {"pool_size": pool_n, "test_words": n_test, "qwen_words": q_n,
                        "evaluation_seed": 123,
                        "learners": {k: {"seed": p.seed, "episodes": p.episodes,
                            "algorithm": getattr(p, "algo", "Q-learning")} for k, p in ag.items()}}
            write_bundle(run_dir, res, table, settings, players, [pool.words[i] for i in words])
            (run_dir / "pool_words.txt").write_text("\n".join(pool.words) + "\n", encoding="utf-8")
            for k, p in ag.items():
                p.save(run_dir / f"{k}.pkl", pool_n)
            st.session_state.eval = dict(table=table, verdict=verdict, det=det, n_pool=pool_n,
                                         evidence_dir=str(run_dir))

        if "eval" in st.session_state:
            ev = st.session_state.eval
            st.success(ev["verdict"])
            if "evidence_dir" in ev:
                evidence = Path(ev["evidence_dir"])
                st.caption(f"Evidence and checkpoints saved to {evidence}")
                st.download_button("Download per-puzzle results", (evidence / "games.json").read_bytes(),
                                   file_name="games.json", mime="application/json")
                st.download_button("Download run settings", (evidence / "manifest.json").read_bytes(),
                                   file_name="manifest.json", mime="application/json")
            #st.dataframe(ev["table"], width="stretch")
            st.dataframe(ev["table"], width="stretch")
            det, names = ev["det"], list(ev["det"])
            palette = ["#8e6bbf" if n.startswith("Qwen") else "#e07b39" if n.startswith("Value") else
                       "#2a9d5c" if n.startswith("Policy") else "#4c78a8" for n in names]
            short = [n.split(" (")[0] for n in names]
            fig, ax = plt.subplots(1, 3, figsize=(14, 3.6))
            wr = [100 * det[n]["win"] for n in names]
            err = [[max(0.0, 100 * (det[n]["win"] - det[n]["ci"][0])) for n in names], [max(0.0, 100 * (det[n]["ci"][1] - det[n]["win"])) for n in names]]
            ax[0].bar(short, wr, yerr=err, color=palette, capsize=4); ax[0].set_title("Win rate % (95% interval)")
            ax[0].set_ylim(max(0, min(wr) - 10), 101)
            ax[1].bar(short, [det[n]["ret"] for n in names], color=palette); ax[1].set_title("Mean return (higher = better)")
            w = 0.8 / len(names)
            for i, n in enumerate(names):
                ax[2].bar(np.arange(7) + i * w, 100 * det[n]["dist"] / det[n]["dist"].sum(), w, label=short[i], color=palette[i])
            ax[2].set_xticks(np.arange(7) + 0.4 - w / 2); ax[2].set_xticklabels(["1", "2", "3", "4", "5", "6", "fail"])
            ax[2].set_title("Guesses needed (% of words)"); ax[2].legend(fontsize=8)
            for a in ax[:2]:
                a.tick_params(axis="x", labelsize=8)
            plt.tight_layout(); st.pyplot(fig)
            st.caption("Return = −1 per guess, +10 for a win, −10 for a loss. 'Common words' = words every listed player was tested on.")


# ----------------------------------------------------------------------------- replay
with tab_replay:
    if "agents" not in st.session_state:
        st.info("Train the agents first (Live training tab).")
    else:
        ag, pool = st.session_state.agents, get_pool(st.session_state.pool_n)
        if "replay_word" not in st.session_state:
            st.session_state.replay_word = random.choice(pool.words)
        c1, c2 = st.columns([3, 1])
        c1.text_input("Secret word (any of the pool's words)", key="replay_word", max_chars=5)
        c2.button("🎲 Random word", on_click=lambda: st.session_state.update(replay_word=random.choice(pool.words)))
        word = st.session_state.replay_word.strip().upper()
        if word not in pool.idx:
            st.warning(f"“{word}” is not in the {pool.n:,}-word pool.")
        else:
            players = {ag["value"].name: ag["value"], ag["policy"].name: ag["policy"], "Entropy search (reference)": EntropyAgent()}
            if "qwen" in st.session_state:
                players = {st.session_state.qwen.name: st.session_state.qwen, **players}
            env = WordleEnv(pool)
            cards = "".join(game_card(n, play_game(env, p, pool.idx[word])) for n, p in players.items())
            st.markdown(f"<div style='display:flex;gap:10px;flex-wrap:wrap'>{cards}</div>", unsafe_allow_html=True)
            st.caption("🟩 right place · 🟨 wrong place · ⬛ absent · “left” = words still possible after the clue. "
                       "Qwen appears here after it has been included once in an evaluation.")


# ----------------------------------------------------------------------------- play the game
CLASSIC = "Classic Wordle (2,500 answers · 14,947 accepted guesses)"
BIG = "10K pool (the game the AIs train on)"


def new_game():
    mode = st.session_state.get("pmode", CLASSIC)
    if mode == CLASSIC:
        pool, answers = get_classic()
        key = "classic"
        #secret = int(random.choice(answers))

        secret = int(answers[random.randrange(len(answers))])
    else:
        pool, answers, key = get_pool(n_words), None, n_words
        secret = random.randrange(pool.n)
    env = WordleEnv(pool)
    env.reset(secret, answers)
    st.session_state.pgame = dict(env=env, rows=[], pool=pool, key=key, rng=np.random.default_rng(), hint=None)


with tab_play:
    st.radio("Game mode", [CLASSIC, BIG], horizontal=True, key="pmode", on_change=new_game)
    if "pgame" not in st.session_state:
        new_game()
    G = st.session_state.pgame
    env, rows, pool = G["env"], G["rows"], G["pool"]
    st.caption(f"Type any of the {pool.n:,} accepted 5-letter words. You have {env.max_turns} guesses. "
               "🟩 right place · 🟨 wrong place · ⬛ not in the word.")
    left, right = st.columns([3, 2])
    with left:
        st.markdown("".join(f"<div>{tiles(*rows[r]) if r < len(rows) else empty_tiles()}</div>" for r in range(env.max_turns)),
                    unsafe_allow_html=True)
        if not env.done:
            with st.form("guess_form", clear_on_submit=True):
                word = st.text_input("Type your guess and press Enter", max_chars=5, placeholder="e.g. CRANE")
                submitted = st.form_submit_button("Guess", type="primary")
            if submitted:
                w = word.strip().upper()
                if len(w) != 5 or not w.isalpha():
                    st.warning("Please enter exactly 5 letters.")
                elif w not in pool.idx:
                    st.warning(f"“{w}” is not in the word list.")
                elif env.used[pool.idx[w]]:
                    st.warning(f"You already guessed {w}.")
                else:
                    env.step(pool.idx[w])
                    rows.append((w, env.patterns[-1]))
                    G["hint"] = None
                    st.rerun()
        elif env.won:
            st.success(f"🎉 Solved in {len(rows)} guess{'es' if len(rows) != 1 else ''}! The word was **{pool.words[env.secret]}**.")
        else:
            st.error(f"Out of turns. The word was **{pool.words[env.secret]}**.")
        st.button("🔄 New game", on_click=new_game)
    with right:
        st.markdown(keyboard(rows), unsafe_allow_html=True)
        if not env.done:
            st.write(f"**Guesses left:** {env.turns_left}  ·  **Possible answers left:** {len(env.cand):,}")
            if len(env.cand) <= 40:
                with st.expander("Show possible answers"):
                    st.write(", ".join(pool.words[i] for i in env.cand))
            st.markdown("**💡 Ask an AI for a hint**")
            helpers = {"Entropy search": EntropyAgent()}
            if "agents" in st.session_state:
                helpers["Value-based RL"] = st.session_state.agents["value"]
                helpers["Policy-based RL"] = st.session_state.agents["policy"]
            helpers["Qwen (frozen LLM)"] = None
            hc = st.columns(len(helpers))
            for col, (name, helper) in zip(hc, helpers.items()):
                if col.button(name, key=f"hint_{name}", use_container_width=True):
                    try:
                        if helper is None:
                            helper = load_qwen(G["key"])
                        obs = env.observe(G["rng"])
                        G["hint"] = f"{name} suggests **{pool.words[helper.act(env, obs)]}**"
                    except Exception as ex:
                        G["hint"] = f"{name} unavailable: {type(ex).__name__}: {ex}"
            if "agents" not in st.session_state:
                st.caption("Train the RL agents (Live training tab) to unlock the Value / Policy hints.")
            if G["hint"]:
                st.info(G["hint"])


# ----------------------------------------------------------------------------- how Qwen works
with tab_qwen:
    st.markdown("""
### How the frozen Qwen player works
Qwen2.5-0.5B-Instruct is a language model that is **never trained here** (its weights stay frozen). It is used like a multiple-choice test taker:

1. **Prompt.** We write the game state as text: the guesses so far with GREEN / YELLOW / GRAY feedback, how many words are still possible
   (listed if 15 or fewer), the guesses left, and a menu of the **20 legal options**, each given a one-letter label (`A = SLATE, B = CRANE, …`).
2. **One forward pass.** Qwen reads the prompt and produces a score (logit) for every possible next token.
3. **Pick the best label.** We read only the scores of the 20 label letters (each is verified to be a single token) and play the word whose
   label scored highest. This guarantees Qwen always answers with a legal word, and needs one forward pass instead of text generation.

Value-based and policy-based RL **learn** from 10,000 games which kind of guess pays off; Qwen only uses what it already knows from pre-training.
""")
    if "qwen_word" not in st.session_state:
        st.session_state.qwen_word = random.choice(get_pool(n_words).words)
    qpool = get_pool(n_words)
    c1, c2 = st.columns([3, 1])
    c1.text_input("Secret word for the demo (any word in the pool)", key="qwen_word", max_chars=5)
    c2.button("🎲 Random word", key="qrand", on_click=lambda: st.session_state.update(qwen_word=random.choice(qpool.words)))
    qw = st.session_state.qwen_word.strip().upper()
    if qw not in qpool.idx:
        st.warning(f"“{qw}” is not in the {qpool.n:,}-word pool.")
    else:
        qenv = WordleEnv(qpool)
        qenv.reset(qpool.idx[qw])
        first = qenv.observe(np.random.default_rng(0))
        st.markdown("**What Qwen reads on turn 1** (the chat template wraps this text with a system message “You are an expert Wordle player.”):")
        st.code(QwenAgent.user_message(qpool, qenv, first), language="text")

        if st.button("▶ Load Qwen and let it play this word, step by step", type="primary"):
            try:
                q = load_qwen(n_words)
            except Exception as ex:
                st.error(f"Qwen could not be loaded ({type(ex).__name__}: {ex}). Install it with  `pip install torch transformers accelerate`  "
                         "and make sure the first run can download the model (~1 GB).")
            else:
                st.session_state.qwen = q
                rng = np.random.default_rng(1)
                qenv.reset(qpool.idx[qw])
                while not qenv.done:
                    obs = qenv.observe(rng)
                    t0 = time.perf_counter()
                    sc = q.label_scores(qenv, obs)
                    dt = time.perf_counter() - t0
                    pr = np.exp(sc - sc.max()); pr /= pr.sum()
                    pick = int(np.argmax(sc))
                    qenv.step(int(obs.short[pick]))
                    with st.expander(f"Turn {len(qenv.guesses)}: Qwen plays {qpool.words[qenv.guesses[-1]]} "
                                     f"({len(qenv.cand):,} words left)  ·  {dt*1e3:.0f} ms", expanded=True):
                        st.markdown(tiles(qpool.words[qenv.guesses[-1]], qenv.patterns[-1]), unsafe_allow_html=True)
                        df = pd.DataFrame({"label": [QwenAgent.LABELS[i] for i in range(len(obs.short))],
                                           "word": [qpool.words[g] for g in obs.short],
                                           "Qwen score (logit)": np.round(sc, 2), "probability among options": np.round(pr, 3)})
                        st.bar_chart(df.set_index("word")["probability among options"], height=180)
                        #st.dataframe(df, hide_index=True, width="stretch")
                        st.dataframe(df, hide_index=True, use_container_width=True)
                st.success(f"Solved in {len(qenv.guesses)} guesses." if qenv.won else f"Not solved. The word was {qw}.")

    with st.expander("Qwen player source code (agents10k.py → QwenAgent)"):
        st.code(inspect.getsource(QwenAgent), language="python")
