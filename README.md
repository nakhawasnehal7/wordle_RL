# Wordle: reinforcement learning versus a frozen LLM

This project compares Q-learning, PPO, REINFORCE, entropy search, and frozen Qwen2.5-0.5B-Instruct. The primary study has 20 target answers and six extra legal probe words. The extension uses a 10,000-word bank and a shortlist of up to 20 actions. Training and evaluation reuse their respective word banks; these experiments do not establish held-out transfer.

## Install

Open a terminal in this folder. The lightweight implementation was checked with Python 3.14. Python 3.11–3.13 may be preferable for optional PyTorch/Qwen compatibility, but those environments require separate validation. Create and activate a virtual environment:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements-tested.txt
```

On macOS/Linux, activate with `source .venv/bin/activate`. `requirements-tested.txt` pins the lightweight package versions used for validation. `requirements.txt` provides flexible versions instead. Optional Qwen dependencies:

```powershell
python -m pip install -r requirements-llm.txt
```

Qwen needs downloadable pretrained weights and substantial CPU inference time. Its dependencies were not validated in the lightweight clean-environment check; each Qwen run records the versions actually used. No Hugging Face token is required for the public model, though anonymous download rate limits can apply.

## Primary 20-answer experiment

```powershell
python train.py --episodes 50000 --seeds 0 1 2
python Agent10K/compare_rl.py --seeds 0 1 2
```

The first command trains and evaluates tabular Q-learning with entropy as reference. The second trains Q-learning (50,000 games), REINFORCE (38,400 games) and PPO (19,200 games), then tests every frozen player on all 20 answers, saves per-seed checkpoints, and plots training curves. Use `--qwen` on either command to include frozen Qwen in the same evaluation. Different training budgets and encodings prevent a controlled sample-efficiency or algorithm-only interpretation.

Quick integration run (not final benchmark settings):

```powershell
python Agent10K/compare_rl.py --seeds 0 --q-episodes 100 --ppo-iterations 2 --reinforce-iterations 2
```

## 10,000-word extension

```powershell
python Agent10K/train_10k.py --words 10000 --episodes 10000 --seed 0 --test-words 500 --qwen
```

With `--qwen`, all players now default to the same 500 secrets. Without `--qwen`, the command evaluates only Q-learning, PPO and entropy. `--eval-seed` defaults to 123. `--qwen-words 50` explicitly requests a smaller LLM subset; paired metrics then use only the shared 50 puzzles and must not be presented as a 500-puzzle four-player comparison.

For a fast check:

```powershell
python Agent10K/train_10k.py --words 100 --episodes 128 --test-words 20
```

## Dashboard and inference

```powershell
python -m streamlit run Agent10K/app_10k.py
python Infer/infer_10k.py --model results/YOUR_RUN/models/policy_ppo.pkl --secret CRANE
python Infer/infer_10k.py --model results/YOUR_RUN/models/value_qlearning.pkl --solve
```

Replace `YOUR_RUN` with the generated extension run folder. The secret must belong to that run's pool. The dashboard allows Qwen to play the full evaluation count, warns about smaller subsets, and offers result/settings downloads. The inference script consumes extension checkpoints; primary policy checkpoints are pickled `PolicyPlayer` objects for Python evaluation. Load checkpoints only from trusted sources.

## Saved evidence and timing

Every CLI run creates a unique `results/` folder. Existing checkpoints, figures and results are not silently overwritten. Each evaluation bundle includes:

- `games.json`: guesses, feedback, wins, turns, returns, and timing for each puzzle (and each primary seed).
- `manifest.json`: settings, ordered evaluation words, source/data hashes, package versions, platform/CPU information, and Qwen model/quantization status when applicable.
- `summary.csv` and `requirements-observed.txt`.
- Trained checkpoints. Extension runs also include `pool_words.txt`; primary comparisons include the training figure.

Selection time measures action selection. End-to-end turn time additionally includes observation/feature preparation and game updates, but excludes model loading and application/UI/network overhead. Extension timing summaries use the same common puzzles across players. Mean guesses on shared wins must always be reported with win rates; they exclude puzzles any compared player failed. Wilson intervals are descriptive, and the automatic verdict makes no statistical superiority claim.

The existing `q_50k_qwen.pkl`, notebook, and root training image are retained as historical artifacts; they are not regenerated evidence for the new runs. In particular, the old notebook is a standalone experiment and is not the authoritative extension entry point. New results may differ from historical screenshots. Preserve run manifests and checkpoints before updating report tables.

## Checks

```powershell
python -m unittest discover -s tests -v
python Agent10K/policy_gradient.py
```

The tests check feedback, gradients, checkpoint replay, timing, frozen-policy evaluation and export integrity. All commands work from the repository root without a `PYTHONPATH` workaround. Scripts can also be launched as modules, e.g. `python -m Agent10K.train_10k --help`.

The implementation uses standard Q-learning, REINFORCE and PPO methods; it does not implement an exact-search solver. The extension entropy reference uses sampled entropy plus a 0.3 candidate bonus. RL receives engineered information features while Qwen receives a text prompt, so shared legal actions do not imply identical representations.

The validated primary benchmark is also included under `benchmark_results/primary_20/` so its evidence can be committed to GitHub. Other generated `results/` folders are ignored by Git by default; explicitly include any final extension evidence selected for submission.

`requirements-lock-windows-py314.txt` contains the complete dependency snapshot from the successful fresh Windows/Python 3.14 installation. It can be installed instead of `requirements-tested.txt` on that platform. The fresh environment passed all six tests, all four CLI launch checks, the dashboard startup check, and `pip check`.
