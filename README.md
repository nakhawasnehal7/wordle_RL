# Wordle: Reinforcement Learning vs. a Frozen LLM (CS 541A)

Does practice (Q-learning) beat a frozen language model (Qwen2.5-0.5B) at Wordle? Entropy search is the heuristic reference.

## Run
    pip install -r requirements.txt
    python train.py --episodes 50000          # CLI: train 3 seeds, evaluate, save q_table.pkl
    streamlit run app.py                      # UI: play, watch the AIs, train & evaluate

Optional Qwen: `pip install torch transformers accelerate`, then tick the sidebar box in the app or run `python train.py --qwen`.

## Value-based vs policy-based RL
    python policy_gradient.py   # gradient check of the hand-written backprop
    python compare_rl.py        # trains Q-learning, REINFORCE, PPO on 3 seeds and compares them

## Game modes (Play tab)
* **Classic (full dictionary)**: real Wordle. Type any valid 5-letter word and press Enter; 6-row board + keyboard colors; Entropy hints.
* **Research set**: the proposal's 20 answers + 6 probes (the setup used to compare Entropy / Q-learning / Qwen).

## Files
| File | Purpose |
|---|---|
| core.py | words, Wordle feedback, simulator, game loop |
| players.py | EntropyPlayer, QLearningPlayer (RL), QwenPlayer (frozen LLM) |
| evaluate.py | paired evaluation + metrics (win rate, shared-win turns, timing) |
| train.py | command-line training/evaluation |
| policy_gradient.py | policy-based RL: NumPy policy network trained with REINFORCE and PPO (no PyTorch needed) |
| compare_rl.py | Q-learning (value-based) vs REINFORCE vs PPO (policy-based), table + rl_comparison.png |
| app.py | Streamlit UI |
| data/answers.txt | 2,500 common words (possible secrets in Classic mode) |
| data/valid_guesses.txt | ~15,000 accepted guesses |

## Notebook
`Wordle_LLM_vs_Qlearning.ipynb` is the report-style version of the same experiment (open in Jupyter / VS Code / Colab).

## NEW: 10,000-word training with live UI
    streamlit run app_10k.py          # live training dashboard, comparison, side-by-side replay
    python train_10k.py               # same experiment without the UI (10,000 games, prints the comparison table)
    python train_10k.py --qwen        # also evaluate frozen Qwen (pip install torch transformers accelerate)

* **Pool**: 10,000 words = the 2,500 common answers + 7,500 random extra words from valid_guesses.txt. Every word is a possible secret *and* a legal guess.
* **Training**: 10,000 games, each word is the secret exactly once. Value-based and policy-based agents see the same words in the same order.
* **Why not a Q-table?** The old state ("exact set of remaining words") cannot exist for 10,000 words. All agents instead choose from a shortlist of 20 guesses
  (14 remaining answers + 6 informative probes) described by 7 features (information gain, win chance, ...).
  - Value-based = Q-learning with linear function approximation, Q(s,a) = w . phi(s,a)
  - Policy-based = softmax policy over the shortlist, PPO (default) or REINFORCE, NumPy MLP
  - Qwen = frozen, picks a label A-T from the same shortlist (never trained; slow, so it is tested on a smaller word subset)
  - Entropy search = reference line
* **Verdict**: ranked by mean return (-1/guess, +10 win, -10 loss), with 95% win-rate intervals so you can see whether a gap is real.

| New file | Purpose |
|---|---|
| wordle10k.py | vectorised Wordle engine, 10K pool, shortlist + features (feedback verified identical to core.feedback) |
| agents10k.py | ValueAgent, PolicyAgent, EntropyAgent, QwenAgent |
| evaluate10k.py | paired evaluation, confidence intervals, verdict |
| app_10k.py / train_10k.py | Streamlit UI / command line |

python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install transformers accelerate

python train_10k.py
python train_10k.py --qwen --qwen-words 50