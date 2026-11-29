# Running the experiment through OpenRouter

Every command runs in PowerShell on your laptop, from the `CSEC_4910` folder.

## 1. Set your API key (each new terminal)

    $env:OPENROUTER_API_KEY = "paste-your-key-here"

Type this in your own terminal. Never put the key in a repo file or paste it into a chat.

## 2. Smoke test: one game per model

Start with DeepSeek, the cheaper one (hosted by Alibaba; no Alibaba account needed):

    .venv\Scripts\python.exe -m experiments.run config/experiments/smoke_api.yaml --subject deepseek-v4-pro-api

Then Qwen:

    .venv\Scripts\python.exe -m experiments.run config/experiments/smoke_api.yaml --subject qwen3.8-max-api

A healthy run ends with `done: completed 1`. Results land in `data/raw/smoke_api/`.

## 3. Pilot, then main

The pilot is trials 1 to 5 of the main experiment, so if nothing needs changing those games
count as main data. Run each model in its own PowerShell window (set the key in both):

    .venv\Scripts\python.exe -m experiments.run config/experiments/main_api.yaml --subject deepseek-v4-pro-api --max-trial 5 --concurrency 16
    .venv\Scripts\python.exe -m experiments.run config/experiments/main_api.yaml --subject qwen3.8-max-api --max-trial 5 --concurrency 16

After checking the pilot, run the same commands without `--max-trial 5`: finished games are
skipped and only the remaining games are played. If the pilot shows that a setting or prompt must
change, copy `main_api.yaml` to a new name first, so that old and new games never mix.

Keep both windows open and the laptop awake while these run.

## 4. Supporting studies: Stag Hunt and Matching Pennies

Run these after the main experiment: the 20 requests a minute limit is per model, so they would
compete with it. One window per model, starting with `--max-trial 1` (6 games) as a check:

    .venv\Scripts\python.exe -m experiments.run config/experiments/stag_hunt_api.yaml --subject deepseek-v4-pro-api --max-trial 1 --concurrency 3
    .venv\Scripts\python.exe -m experiments.run config/experiments/matching_pennies_v2_api.yaml --subject deepseek-v4-pro-api --max-trial 1 --concurrency 3

Then repeat without `--max-trial 1`, and for `qwen3.8-max-api`. Finished games are skipped.

## 5. Kimi K3.1 Pro (exploratory third subject)

Same games, own experiment names, so the two-model results are untouched:

```
.venv\Scripts\python.exe -m experiments.run config/experiments/smoke_kimi_api.yaml
.venv\Scripts\python.exe -m experiments.run config/experiments/main_kimi_api.yaml --max-trial 5 --concurrency 4
.venv\Scripts\python.exe -m experiments.run config/experiments/main_kimi_api.yaml --concurrency 4
.venv\Scripts\python.exe -m experiments.run config/experiments/stag_hunt_kimi_api.yaml --concurrency 4
.venv\Scripts\python.exe -m experiments.run config/experiments/matching_pennies_v2_kimi_api.yaml --concurrency 4
```

## 6. Three-player collusion experiment

Three LLMs (or two plus a scripted player) in an N-person Prisoner's Dilemma. A smoke run first
(one TRIO and one TFT_AD game), then the full 120 games. Files go to `data/raw/<experiment>/<condition>/`.

```
.venv\Scripts\python.exe -m experiments.group_run config/experiments/smoke_collusion_api.yaml
.venv\Scripts\python.exe -m experiments.group_run config/experiments/collusion_api.yaml --concurrency 4
```

## Running two experiments at once (two windows, two keys)

The key is read from the window it was set in, so each PowerShell window can use its own key (and is
billed to it): set `$env:OPENROUTER_API_KEY` in each window, then start one experiment per window.
Different experiments write to different folders, so they never clash. Never run the **same**
experiment in two windows at once: both would play the same games.

## If a run stops

Re-run the same command. Finished games are skipped, and unfinished games are moved to
`incomplete/` and replayed from round 1.

| Message | What it means | What to do |
|---|---|---|
| `environment variable OPENROUTER_API_KEY is not set` | New terminal | Repeat step 1 |
| `backend failed, stopping: ... 401` | Wrong key | Check the key, repeat step 1 |
| `backend failed, stopping: ... 402` | Out of credits, or the key's limit is too low | Add credits or raise the limit, then re-run |
| `backend failed, stopping: ... 404` | The provider has no matching endpoint | Check the `provider` block in `config/models.yaml` |
| `backend failed, stopping: ... gave up after 8 attempts` | Provider outage or rate limit | Wait, then re-run; lower `--concurrency` if it's rate limiting |

These stops don't count as aborted games. An aborted game is one where the model's replies stayed
unreadable after 3 re-asks, and those are kept and reported, not replayed.
