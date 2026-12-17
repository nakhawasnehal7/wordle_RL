# Implementation updates

- Standardized imports under `Agent10K`; direct script and module launches work from the repository root.
- Corrected README paths and removed instructions for the missing `app.py`.
- Added unique experiment folders, per-puzzle JSON, summary CSV, environment/settings manifests, ordered word lists, source/data hashes and checkpoint exports.
- CLI Qwen defaults to the full evaluation set; dashboard supports the full requested evaluation count and warns when Qwen uses fewer puzzles.
- Removed statistical superiority claims based on confidence-interval overlap.
- Added action-selection and end-to-end turn measurements. End-to-end includes feature preparation and environment updates, not model loading, UI or network overhead.
- Added frozen-policy primary evaluation/checkpoint exports, including PPO and optional Qwen.
- Added a pinned lightweight dependency list, optional LLM requirements, automated checks, and non-overwrite protection.

The original Q-learning checkpoint and historical graph/notebook remain unchanged. Learning algorithms, rewards, word banks and Qwen prompt contents were preserved.

## New primary results and report follow-up

A new full primary comparison trained seeds 0, 1 and 2 with the original default budgets. Frozen-policy tests covered all 20 primary answers for each seed:

| Player | Wins per seed | Mean guesses on own wins, across seeds |
|---|---|---|
| Entropy | 20/20 (deterministic reference) | 2.90 |
| Q-learning | 20/20 for all three seeds | 3.42 |
| PPO | 20/20 for all three seeds | 3.28 |
| REINFORCE | 18/20, 18/20 and 17/20 | 3.64 |

The recorded primary comparison is under `results/primary_comparison_20261217T012028Z_43ef3f4e/` and is copied to `benchmark_results/primary_20/` for inclusion in the repository. Read `summary.csv` and `games.json` for returns, variability and per-seed outcomes. Shared-win averages differ because REINFORCE fails some answers; the table above uses each player's own successful puzzles. For Q-learning, PPO and entropy, every answer succeeds, so their own-win means also cover the full bank.

Qwen was not rerun. Its historical four-of-20 score must not be relabeled as part of this fresh paired evaluation. The report can now include the fresh PPO primary result, replacing the statement that no primary PPO evaluation is available. Clearly separate the fresh non-LLM comparison from historical Qwen results. No universal superiority or held-out transfer claim follows.

The historical 500-puzzle Qwen extension numbers have not been independently regenerated. A new matching run can be launched with the full extension command in README; its evidence will be saved in a separate folder. Do not replace historical report values with smoke-test outcomes.

The report's `PYTHONPATH` workaround is no longer required for this updated code. Use the current README commands for reproduction. No Overleaf report or GitHub remote was modified by these implementation changes.
