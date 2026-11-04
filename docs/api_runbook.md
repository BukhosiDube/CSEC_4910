# Running the experiment through OpenRouter

Every command runs in PowerShell on your laptop, from the `CSEC_4910` folder.

## 1. Set your API key (each new terminal)

    $env:OPENROUTER_API_KEY = "paste-your-key-here"

Type this in your own terminal. Never put the key in a repo file or paste it into a chat.

## 2. Smoke test: one game per model

Start with DeepSeek, the cheaper one:

    .venv\Scripts\python.exe -m experiments.run config/experiments/smoke_api.yaml --subject deepseek-v4-pro-api

Then Qwen:

    .venv\Scripts\python.exe -m experiments.run config/experiments/smoke_api.yaml --subject qwen3.8-max-api

A healthy run ends with `done: completed 1`. Results land in `data/raw/smoke_api/`.

## 3. Pilot, then main

    .venv\Scripts\python.exe -m experiments.run config/experiments/pilot_api.yaml --subject deepseek-v4-pro-api --concurrency 16
    .venv\Scripts\python.exe -m experiments.run config/experiments/main_api.yaml --subject deepseek-v4-pro-api --concurrency 16

Keep the laptop awake while these run. DeepSeek's prices double on weekdays 01:00-04:00 and
06:00-10:00 UTC (9 pm-midnight and 2-6 am Eastern, during daylight time).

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
