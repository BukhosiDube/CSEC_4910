# Data archive (game logs)

The game logs are too large for GitHub (about 1 GB), so they are kept out of the repository and shared as a
zip file. The code, configs, and all derived results (`results/`) are in this repository.

* Archive: `CSEC_4910_data_v1.zip`. In the thesis submission (`CSEC_4910_Submission.zip`) the data are
  already in place under `data/`, so no separate download is needed.
* Built by `python -m experiments.pack_data`; the zip's
  `MANIFEST.txt` records the code commit and lists every file with its size and SHA-256.
* This file is also `README.md` inside the zip.

## How to use it

Unzip into the project folder so that the logs sit at `data/raw/...`, then every analysis command works
as in the README of the repository, for example:

    .venv\Scripts\python.exe -m analysis.descriptives
    .venv\Scripts\python.exe -m analysis.collusion

Each game has up to four files, written by `storage/` (field definitions: `storage/schema.py`):

| File | What it holds |
|---|---|
| `trial_XX.summary.json` | Settings (`spec`), status, scores, comprehension-check results, tokens. Written last: **a game is finished if and only if this file exists.** |
| `trial_XX.rounds.jsonl` | One line per round: both moves (three in the group game), payoffs, scores, the `<reasoning>` block and the hidden thinking. |
| `trial_XX.calls.jsonl` | Every request: full prompt, raw reply, thinking, tokens, cost, model id, provider, latency, attempt number, kind (`move` or `comprehension`). |
| `trial_XX.transcript.txt` | A readable log of the game, for skimming. |

`incomplete/` folders hold the leftovers of games that were interrupted (server or credit errors) and then
replayed from round 1. They are kept for audit and are never read by the analysis.

## What is in it

Two-player games: `data/raw/<experiment>/<phase>/<model>/<condition>/trial_XX.*`.
Three-player games: `data/raw/<experiment>/<condition>/trial_XX.*`.

| Folder | Finished games | Used in the thesis |
|---|---|---|
| `main_api` | 560 (DeepSeek V4 Pro 0813, Qwen3.8 Max 0902; 14 conditions x 20 trials; trials 1-5 were the pilot) | Yes: main study |
| `stag_hunt_api` | 240 | Yes: supporting study |
| `matching_pennies_v2_api` | 240 | Yes: supporting study (prompt v2) |
| `collusion_api` | 120 (three-player PD: DeepSeek, Qwen, Kimi K3.1 Pro; 6 conditions x 20 trials) | Yes: appendix |
| `matching_pennies_api` | 6 (prompt v1 check games, Qwen) | No: replaced by prompt v2 (disclosed in Methods) |
| `main_kimi_api` | 85 of 280 (Kimi K3.1 Pro as a third two-player subject; 2 unfinished) | No: dropped on 2026-11-30 before completion |
| `smoke_api`, `smoke_kimi_api`, `smoke_collusion_api` | 2, 1, 2 | No: pipeline checks only |

Other folders:

* `data/labels/classifier_v1`, `classifier_v2`: rubric development runs (79 texts). `classifier_v3/labels.jsonl`:
  GLM-5.3's labels for all 73,120 reasoning texts (Method 6). Its agreement with the hand labels was too low
  (Cohen's kappa 0.29 vs the planned 0.6), so these labels are reported but not used as evidence.
* `data/hand_labels/`: the 75-text blind validation sample and the student's hand labels (also in git).

All model calls went through OpenRouter, every subject served by Alibaba, GLM-5.3 by Novita (fp8). The files
contain no API keys.
