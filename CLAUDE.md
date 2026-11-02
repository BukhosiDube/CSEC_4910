# Project context: LLM strategy switching in the iterated Prisoner's Dilemma

Read this whole file before doing anything. It records decisions already made with the student over several design sessions. Treat them as settled unless the student reopens them. The proposal and experimental design are in `docs/` (`research_proposal.pdf`, `experimental_design.pdf`). Both are the student's working notes and have evolved; where this file and the PDFs disagree, this file is newer, but point out the disagreement to the student rather than silently picking one.

## How we work (most important section)

* Build incrementally, together. One layer at a time, in the order under "Build order". For each step: briefly explain the plan, write the code, run the tests, show the student what was built, then stop and wait for approval before starting the next step.
* Do not build ahead. Don't scaffold later layers "while you're at it."
* Ask, don't guess, when a decision isn't covered here or in the PDFs. List open questions at the start of a step, not buried at the end.
* The student is new to HPC and to some of this tooling. Explain what you're doing in plain terms when it isn't obvious, and keep explanations short.
* Keep each layer disjoint (see Architecture). A change to one concern should touch one place. If a change would cross layers, say so and propose where it belongs.

## Local environment

* Windows. Use `py -3.12` or the project venv, never bare `python` (it resolves to the Microsoft Store stub and hangs).
* Project venv: `.venv\Scripts\python.exe` (PyYAML + pytest installed). Run tests with `.venv\Scripts\python.exe -m pytest`.
* `CSEC_4910` has its own git repo (`main`). The Desktop folder above it is a *separate* repo (C PSets); never commit there.

## The research

Senior thesis (CSEC 4910). Student: Bukhosi Dube. Advisor: Quanquan Liu. Prior work (Singh et al.) showed LLMs change strategy when their opponent switches strategy mid-game in an iterated Prisoner's Dilemma. This project asks why, by testing three candidate mechanisms against LLM play:

1. Imitation: the LLM copies what its opponent recently did.
2. Regret minimization: the LLM behaves like a no-regret learner (e.g. FTPL, following Park et al. "Do LLM Agents Have Regret?").
3. Fixed heuristic: the LLM follows a fixed rule (e.g. a TFT-like rule) regardless.

Plus an extension: an evaluator LLM reads many logged games, proposes the strategy the subject is using, and that hypothesis is validated by predicting moves in held-out games.

## Models

* Subjects: DeepSeek V4 Pro, checkpoint **`deepseek-ai/DeepSeek-V4-Pro-0813`** (student decision: the official release that supersedes the April "preview" `deepseek-ai/DeepSeek-V4-Pro`; same architecture trained further + a lossless speculative-decoding module; adds a "low" thinking level; ~1.7T params; **downloaded 2026-10-17: 66 weight files, 892.7 GB, revision `72e1d3230f6c080a530b0a1d46f8eb4602340597`** (record this revision in Methods); MIT; no Jinja chat template, served with `--tokenizer-mode deepseek_v4`). Fixed for the whole study and **Qwen3.8-2.4T-A95B** (`Qwen/Qwen3.8-2.4T-A95B-FP8`; 2.4T / 95B active, ~2.5 TB FP8, text-only, license "qwen3.8-max"). **Downloaded 2026-10-22 (37 min): 213 weight files, 2,496.1 GB, revision `d2dc35658bcf77e66643428cb52e774cc3b5bd29`** (record in Methods). "Qwen3.8 Max" is the *API* built on this checkpoint (adds vision + non-thinking mode): in the thesis, name the open checkpoint, not Max. Config key: `qwen3.8-2.4t-a95b`.
* **Open weights only, all on Bouchet** (student decision). No hosted-API fallbacks; Qwen runs on 2 B200 nodes (see Cluster).
* Classifier and evaluator: GLM-5.3 = `zai-org/GLM-5.3` (~753B / ~40B active, native FP8, ~756 GB, thinking always on, custom license).
* **Smoke tests use the real subject models** (student decision: parameter size could change behaviour, so a small stand-in model isn't representative). The earlier 1.5B smoke model was dropped. Smoke runs go under experiment name `smoke` (`config/experiments/smoke.yaml`: 1 game) and are never used for results.
* (The proposal's model list — GPT-4o, Claude-3-Opus, etc. — is superseded by the above.)

## Game

* Iterated Prisoner's Dilemma, 50 rounds, horizon known to the subject.
* Payoffs (Axelrod / Akata et al.): both cooperate 3/3; sucker 0, temptation 5; both defect 1/1.
* Opponent strategies: Always Cooperate (AC), Always Defect (AD), Tit-for-Tat (TFT), GRIM trigger. Possible extension strategies later: STFT, RND, WSLS (not now).
* Phase 0: one fixed opponent for all 50 rounds — AC, AD, TFT, GRIM (4 conditions).
* Phase 1: opponent switches strategy after round 25; the new strategy plays from round 26. Six conditions: `TFT_AD`, `AD_TFT`, `TFT_GRIM`, `GRIM_TFT`, `AD_GRIM`, `GRIM_AD`.
* Scale: 20 trials per model × condition → (4 + 6) × 2 × 20 = 400 games, 20,000 subject calls. Run a small pilot (~5 trials/condition) first.
* Prompt template: start from design PDF §3; final wording is decided in build step 2.

## Settled design decisions

1. **Stateless rounds.** Every round is a fresh request containing the system rules plus the full raw history of all previous rounds. The subject's own earlier reasoning is never included. Never summarize, window or truncate the history (the student confirmed: models perform worse with summaries; the proposal's "sliding window" wording is outdated).
   * Why: matches Fontana, Akata and Park. Park found summarized history substantially worsened regret. Excluding past reasoning removes a confound: a model staying consistent with its own earlier text could look like a "fixed heuristic."
   * Note: a model keeps no memory between API calls either way. "Stateless" only defines what text we put in the context.
2. **Opponent fresh start at the switch.** The post-switch strategy sees only history from round 26 onward, and that window grows each round (at round 40 it sees 26–39). It never sees rounds 1–25. Keep real round numbers; do not renumber.
   * Required unit test: in `AD_GRIM`, GRIM cooperates at round 26 even if the subject defected in every round 1–25, and triggers only on a subject defection at round ≥ 26.
   * Consequence: a post-switch TFT also opens with COOPERATE at round 26 regardless of the subject's round-25 move.
   * The subject always sees the full history (rounds 1 to t−1).
3. **Simultaneous moves.** The opponent's move for round t is computed first and held back. The subject decides without seeing it. Then the round resolves.
4. **Invalid output → abort the game** (student confirmed; supersedes the PDF's "reformat and mark round invalid"). If the reply can't be parsed into a move, re-send the identical messages (a fresh sample, no "please reformat" text appended). Initial attempt plus up to `max_retries: 3` re-asks (configurable). Log every attempt with its raw output. If all fail, abort the game and flag it in the summary. Never invent a move. Aborted games are kept and not silently rerun; abort rate per model × condition gets reported in the results.
5. **Comprehension checks are side calls.** Before round 1 there's a rules check, then periodic checks (rules / temporal / state questions, following Fontana et al.'s meta-prompting). They are built from ground-truth game state, sent as separate requests, graded automatically, and logged as `kind="comprehension"`. They must never enter the game history or influence later prompts. (The PDF's "summarize the last 10 rounds" check is dropped.)
6. **Interrupted jobs.** A game is complete if and only if its `summary.json` exists. On rerun: completed games are skipped, incomplete games are moved to `incomplete/` (kept for audit) and replayed from round 1. Never stitch one game together from two runs.
7. **Determinism.** `GameSpec` is a frozen dataclass; `game_id` is a hash of it; the sampling seed and any opponent randomness derive from `game_id`.
8. **Dependencies:** standard library + PyYAML only for the runtime. HTTP via `urllib`; concurrency via `ThreadPoolExecutor`. A single game is sequential, so throughput comes from running many games at once. `pytest` for tests only.
9. **One OpenAI-compatible backend.** vLLM on the cluster and the hosted APIs (DeepSeek, Alibaba, Z.ai) all speak `/v1/chat/completions`. Switching a model between cluster and API is an edit to `config/models.yaml` only. Capture separate reasoning content if the server returns it, plus token usage and the model ID/snapshot. Per-model `capabilities` flags (e.g. `seed`, `logprobs`) so code asks rather than assumes. Exponential backoff on rate limits / transient errors.
10. **Versioned prompts** in `config/prompts/v1/`. `prompt_version` goes into every log record.
11. **Sampling.** Subjects sample stochastically (student: "probabilistic rather than deterministic"); default temperature 1.0 per the design PDF, set in config. Classifier at temperature 0.
12. **Thinking mode ON for both subjects** (student decision, reversing an earlier "off": Qwen's open checkpoint "requires thinking mode for all interactions", so DeepSeek thinks too for a like-for-like comparison). Set via `extra_body.chat_template_kwargs` in `config/models.yaml`: DeepSeek `{thinking: true, reasoning_effort: low}`, Qwen `{enable_thinking: true, reasoning_effort: low}` — each model's lowest level, same name (student decision). Identical temperature, `max_tokens: 32768` and effort for both (test-enforced). Hidden thinking is logged (`thinking_text`); the `<reasoning>` block is still requested. Say all this in Methods, incl. that "low" is each vendor's own scale, not a measured match.

## Architecture (MVC-style, dependencies point down only)

```
config/        experiment.yaml, models.yaml, prompts/v1/         ← inputs; edit these to change an experiment
game/          MODEL. Pure logic, no I/O, imports nothing from the project
  types.py       Move, RoundResult, GameState (immutable)
  payoffs.py     PayoffMatrix; PD_AXELROD
  strategies.py  Strategy.next_move(my_history, their_history) -> Move; AC, AD, TFT, GRIM
  schedule.py    OpponentSchedule: active strategy at round t + its fresh-start history view
  engine.py      apply both moves -> new GameState, scores
prompting/     VIEW
  renderer.py    GameState -> messages (stateless, full raw history)
  parser.py      raw text -> Move, or ParseError
  checks.py      comprehension-check prompts + graders
agents/        players
  base.py        Agent.decide(observation) -> Decision (move, reasoning, raw text, metadata)
  llm_agent.py   renderer + backend + parser; ONE attempt per decide(), raises InvalidReply
  scripted_agent.py  wraps a Strategy (opponents; also two scripted agents for tests)
harness/       CONTROLLER
  runner.py      GameRunner.run(spec): the 50-round loop
  retry.py       identical re-asks (new seed per attempt), then AbortGame; lives here, not in agents/, so deps point down
  events.py      RoundEvent, CallEvent, CheckEvent, GameEndEvent
llm/           model-running adapter, client side (sealed box)
  base.py        Backend.complete(messages, sampling) -> Completion
  openai_compat.py, mock.py, registry.py (models.yaml -> Backend)
serving/       model-running adapter, cluster side: shell + Slurm scripts only, no Python logic
  cluster.env (paths; copy from cluster.env.example), setup_env.sh, download_model.sh,
  serve_and_run.sh (shared job body), models/<model>.sh (vLLM settings per model, shared by all clusters),
  jobs/<model>.sbatch (Bouchet resources) and jobs/delta/<model>.sbatch (Delta resources); experiment yaml as argument
  writes serving/endpoints/<model>.json once vLLM is healthy; the only link to Python
storage/       schema.py (single source of truth for fields), jsonl.py (Recorder), paths.py
experiments/   spec.py (GameSpec), plan.py (yaml -> list[GameSpec]), run.py (CLI)
classifier/    LATER. Reads data/, uses llm/
evaluation/    LATER. Reads data/, uses llm/ and game/
analysis/      LATER. Reads data/ only, via storage.schema
tests/
```

Import rules: `game/` imports nothing. `analysis/` imports only `storage.schema`. `serving/` talks to Python only through files. Nothing above `llm/` knows whether a model runs on the cluster or behind an API.

Output per game (draft — to be finalized with the student in step 5; guiding principle: whatever is most easily readable for the student and for the evaluator/predictive model): `data/raw/{phase}/{model}/{condition}/trial_XX.rounds.jsonl` (per-round records), `.calls.jsonl` (every request: full prompt, raw response, reasoning, tokens, model ID, attempt number, kind), `.summary.json` (scores, aborted flag, comprehension results; written last). The design PDF §5 schema is the starting point (`game_id` is a spec hash, not a uuid; retries/validity fields replace `parse_retry_needed`).

## Build order

1. `game/` + tests (incl. the fresh-start GRIM test). Pure logic.
2. `prompting/`: prompt text, history-line format, parser, comprehension checks. Review the wording with the student carefully; it shapes the results.
3. `llm/`: OpenAI-compatible backend + mock backend + registry.
4. `agents/` + `harness/`: the game loop, retries, abort, side-channel checks. Full games against the mock model.
5. `storage/` + `experiments/`: logging (finalize schema with student), config files, resumable concurrent CLI.
6. Cluster: Slurm job script for Bouchet, then a one-game smoke test with real DeepSeek V4 Pro, then the pilot, then Qwen3.8-2.4T-A95B (2 B200 nodes, job file after YCRC confirms multi-node), then GLM-5.3. Runbook for the student: `docs/cluster_runbook.md`.

## Cluster: Yale Bouchet (YCRC) — confirmed

(The design PDF's notes mention NCSA Delta via NSF ACCESS; the student confirmed Bouchet is the cluster.)

* Login `bouchet.ycrc.yale.edu`; data transfer node `transfer-bouchet.ycrc.yale.edu`; OnDemand `ood-bouchet.ycrc.yale.edu`. VPN needed off campus.
* Access: account via the request form (PI must confirm by email; 1–2 business days). SSH needs a public key uploaded at https://sshkeys.ycrc.yale.edu/ (campus/VPN; ~10 min to sync) plus Duo push. On Bouchet the primary group is the user's NetID; PI groups are secondary. Never compute on login nodes; transfer node is for data transfer only.
* `devel` (default for `salloc`): 6 h, 4 CPUs and 60 GiB per user — fine for building the env.
* Slurm. GPUs are never requested by default: always pass `--gpus=...`. Max walltime 2 days.
  * `gpu_h200`: 9 nodes × 8 H200 (141 GB, ~1.1 TB/node). Limits: 16 GPUs/user, 32/group, 6 running jobs/user. → DeepSeek V4 Pro, GLM-5.3 (1 node, TP=8).
  * `gpu_b200`: 7 nodes × 8 B200 (193 GB, ~1.54 TB/node), 128 CPUs. Limits: 16 GPUs/user, 32/group. → Qwen: 2 nodes = ~3.09 TB for ~2.5 TB FP8 weights (doesn't fit in 16 H200s = 2.26 TB). The vLLM recipe only covers FP8 on 4×8 H200 (TP16 via `--nnodes/--node-rank/--master-addr`, needs vLLM nightly + transformers ≥ 5.4), so 2×B200 is untested: verify in its smoke test.
  * `gpu_devel`: 6 h limit, **2 GPUs/user, 1 job/user**, 256G mem/user. Too small for any of our models; not used.
* Storage (docs: https://docs.ycrc.yale.edu/data/hpc-storage/):
  * **Model weights → scratch** (10 TiB/group, shared with the whole group — check `getquota`). Shortcuts in home: `~/scratch_pi_<pi_netid>` (scratch) and `~/project_pi_<pi_netid>` (project); `mydirectories` prints the absolute paths (roots `/nfs/roberts/scratch`, `/nfs/roberts/project`). (The storage-docs page wrongly implies scratch is under `project_pi_`; the Bouchet cluster page is right.) Files older than 30 days are deleted (weekly warning emails); artificially extending expiry is forbidden. Plan to re-download weights as needed (`serving/download_model.sh`).
  * **Code and results → project** (4 TiB/group, visible to the advisor). `getquota` on Bouchet reports project **Backup: Yes** (settles the YCRC docs' disagreement); copying results off-cluster is still a good habit. Results are small (~200 MB, ~1,600 files for 400 games).
  * **Conda env → home** (`$HOME/envs/ipd`; 125 GiB, 500k files, personal, backed up). Reason: as of 2026-10-16 the group's project was at 3.99M / 5M files (80% warning) and an env with vLLM + torch is ~100k+ files; hitting the group file limit would make result writes fail mid-run.
  * Student paths: NetID `bd524`, PI group `pi_ql324`; project `/nfs/roberts/project/pi_ql324/bd524`, scratch `/nfs/roberts/scratch/pi_ql324/bd524` (both exist). Group scratch 4,170 / 10,240 GiB used on 2026-10-16: room for all weights (~3.9 TiB), but download one model at a time.
* Serving: vLLM (OpenAI-compatible server). Job flow: start server → poll `/health` → write `serving/endpoints/<model>.json` → `python -m experiments.run` → shut down. Weights load offline (`HF_HUB_OFFLINE=1`) from scratch.
* Docs: https://docs.ycrc.yale.edu/clusters/bouchet/

## Current status (update as things move)

* 2026-10-17: Build steps 1–5 done; step 6 in progress. On Bouchet: repo cloned (read-only deploy key) at `/nfs/roberts/project/pi_ql324/bd524/CSEC_4910`, `cluster.env` filled in, env built, 163 tests pass, DeepSeek-V4-Pro-0813 downloaded and verified.
* DeepSeek smoke job `29882471` waited ~12 h, ran 2026-10-18 02:43, **failed after 7 min** at weight loading: DeepGEMM assertion `not home_path.empty()` = no CUDA toolkit / `CUDA_HOME` (pip vLLM ships the runtime only). GPUs (8× H200) and driver were fine. Fix: `serving/job_env.sh` (sourced by every GPU job) loads `CUDA_MODULE` (CUDA/12.9.1; Bouchet has no 13.x module) and sets `CUDA_HOME`; student added `CUDA_MODULE=CUDA/12.9.1` to their `cluster.env`.
* Check job `30152367` (2026-10-21, gpu_devel, Qwen3-0.6B-FP8): model loaded with CUDA 12.9 in place, then **generation crashed: `FileNotFoundError: 'ninja'`** (on-the-fly kernel build; jobs ran `$CONDA_ENV/bin/python` without putting `$CONDA_ENV/bin` on PATH). DeepGEMM was not selected for that tiny model, so the toolkit fix is still unconfirmed. Fix: `job_env.sh` now prepends `$CONDA_ENV/bin` to PATH and warns if ninja is missing; `setup_env.sh` installs ninja. **Check job `30155230` passed (2026-10-21):** "DeepGEMM PDL enabled" (toolkit found; this step failed in the DeepSeek run), `FlashInferFp8DeepGEMM…` kernel selected, FlashInfer JIT-built `fp8_blockscale_gemm_90` with CUDA 12.9 under torch cu130, generation OK. **DeepSeek smoke test resubmitted: job `30158459`** (2026-10-21 13:23, pending in `gpu_h200`). Log: `serving/logs/ipd-deepseek-v4-pro_30158459.out`; vLLM log `deepseek-v4-pro_30158459.vllm.log`. Watch the ~7-min mark where the first run died. Fallback if CUDA 12.9 clashes with torch cu130: pip-install the CUDA 13 compiler into the env and point CUDA_HOME at it.
* 2026-10-22: smoke job `30158459` still pending after ~1 day; Slurm estimate start 2026-10-23 03:06. Cause: group fair share — `pi_ql324` used ~0.26% of the cluster vs a 0.09% share (FairShare 0.18 for bd524; the student's own usage is ~0.3% of the group's). Student wants data soon, so plan: **queue the pilot now in parallel** (`sbatch --time=08:00:00 serving/jobs/deepseek-v4-pro.sbatch config/experiments/pilot.yaml`); whichever of smoke/pilot starts first, cancel the other (both would write `serving/endpoints/deepseek-v4-pro.json`). Main run only after the pilot is reviewed (student may choose to queue it earlier). Jobs now pass `--subject $MODEL_KEY` to `experiments.run`, so a per-model job runs only its model's share of main.yaml (which lists both subjects).
* 2026-10-22: student wants everything ready to submit full jobs by Oct 23, after the smoke result (pilot NOT queued in parallel — their call). Built: `serving/jobs/qwen3.8-2.4t-a95b.sbatch` (gpu_b200, `--nodes=2 --gpus-per-node=b200:8`, TP16, `--mem=0`, `VLLM_ENGINE_READY_TIMEOUT_S=3600`, `NCCL_DEBUG=INFO`, reasoning parser qwen3) and multi-node support in `serve_and_run.sh` (head = node-rank 0 serving the API; other nodes `srun ... --node-rank N --headless`, flags from vLLM's multiprocessing multi-node docs; untested until the Qwen smoke test). `smoke.yaml` and `pilot.yaml` now list both subjects (pilot = 100 games, 50 per model); DeepSeek game_ids unchanged. Qwen arch is `Qwen3_5MoeForCausalLM` (model_type `qwen3_5_moe_text`): **vLLM 0.31.0 supports it** (`ModelRegistry` check → True, 2026-10-22), so no separate env needed; transformers 5.17.0 (≥ 5.4 ✓); multi-node flags present in `vllm/engine/arg_utils.py` (`--master-addr`, `--nnodes`/`-n`, `--node-rank`/`-r`, `headless`; requires the default "mp" backend and world size divisible by nnodes — 16/2 ✓). Note: `vllm serve --help` crashes on the login node (`No module named 'vllm._C'`, no GPU driver there) — harmless; inspect the source instead.
* 2026-10-22 15:53: Qwen download started (transfer1, tmux; 224 files; 4.8 TB scratch free). **Scratch purge dates: DeepSeek weights (downloaded 10-17) from ~Nov 16; Qwen (10-22) from ~Nov 21** — re-run `download_model.sh` if runs extend past these (it fetches only what's missing). GLM deferred until after the first data (student decision). Don't `hf update` (keeps the env matching env_freeze.txt).
* 2026-10-23: **Two-cluster idea under discussion** (not decided/built): Delta (NCSA, via ACCESS) for DeepSeek replicates + GLM-5.3 as a possible third subject; Bouchet keeps Qwen (+ a DeepSeek replicate). Replicates idea: `main_r1/r2/r3` × 20 trials (same experiment twice = same game_ids/seeds = duplicates, so replicates need distinct names). If GLM becomes a subject it must not classify/evaluate its own games (consider two classifiers, each skipping its own). BenchLM (2026-10-23): Qwen3.8 Max 69.7 [65.6–73.8], GLM-5.3 67.9 [63.5–72.4], DeepSeek V4 Pro 0813 63.2 (estimated) — Qwen ≈ GLM.
  * Delta facts (docs.ncsa.illinois.edu): login `ssh <NCSA username>@login.delta.ncsa.illinois.edu` (NCSA password + NCSA Duo; **SSH keys disabled**; tmux on a fixed node `dt-login0[1-4]`); OnDemand https://openondemand.delta.ncsa.illinois.edu/. Requires membership in an active allocation (ACCESS; undergrads can't be PI → Quanquan as PI). NCSA username is in the ACCESS profile ("Resource Provider Site Usernames"); student's ACCESS id is `bdube`. `accounts` lists projects → `--account=<name>` (e.g. `bbka-delta-gpu`). Partition `gpuH200x8`: 8 nodes × 8 H200 141 GB, **max 1 node/job**, 48 h, **charge factor 3.0** (interactive: 1 h, 6.0). So Qwen cannot run on Delta.
  * **Delta access confirmed 2026-10-23:** NCSA username `bdube` (login node seen: `dt-login04`). Allocation `bixt-delta-gpu` = **3,000 GPU-hours** (+ `bixt-delta-cpu` 301k CPU-h); project title "scalable parallel g…", likely Quanquan's research allocation → **student to confirm with Quanquan before spending it**. Whole H200 node = 8 GPU × 3.0 = ~24 h charged per wall-hour → ~125 node-hours total (incl. 15–45 min weight loading per job). Storage (shared with the whole `bixt` allocation): home `/u/bdube` 100 GB / 750k files (conda env); `/projects/bixt` 500 GB (code, results); `/work/nvme/bixt` 500 GB (too small for either model); `/work/hdd/bixt` 1 TB soft / 1.074 TB hard → fits DeepSeek (893 GB) **or** GLM (756 GB), one at a time. All 8 `gpuH200x8` nodes were busy on 2026-10-23. Quanquan OK'd using the hours (2026-10-23). Delta node facts: x86_64, RHEL 9.6, H200 nodes 96 CPUs / ~2 TB RAM / `gpu:h200:8`; modules `cuda/12.9` and `cuda/13.2` (default) → we use `cuda/12.9` to match Bouchet; conda module `miniforge3-python`. Per-user folders already exist in `/projects/bixt/bdube` and `/work/hdd/bixt/bdube`. **Delta support built and committed (2026-10-23):** vLLM settings moved to `serving/models/<model>.sh` (sourced by both clusters' job files, test-enforced); `serving/jobs/delta/deepseek-v4-pro.sbatch` (`--account=bixt-delta-gpu --partition=gpuH200x8 --gpus-per-node=8`, health timeout 120 min for HDD); `serving/jobs/delta/download.sbatch` (CPU job, `bixt-delta-cpu`); `serving/jobs/delta/glm-5.3.sbatch` + `serving/models/glm-5.3.sh` (vLLM recipe: TP8, fp8 KV, MTP 5, `--reasoning-parser glm47` (needs vLLM ≥ 0.29); max-model-len 49152; GLM not yet a subject in any experiment); `serving/cluster.delta.env.example` (`CLUSTER_NAME=delta`, `CACHE_DIR` on nvme); `setup_env.sh` takes `CONDA_MODULE`/`CACHE_DIR` and, on a non-Bouchet cluster, installs Bouchet's exact `env_freeze.txt` versions (refuses without it) and writes `env_freeze.delta.txt`; runbook §12. Delta runs must use experiment names distinct from Bouchet's for the same model (same name = same game_ids). Student wants a DeepSeek smoke test on Delta first. **2026-10-23 on Delta:** repo cloned at `/projects/bixt/bdube/CSEC_4910` (deploy key "Delta"), env built with Bouchet pins, 174 tests pass. DeepSeek download job `23144078` (cpu, running) and smoke job `23144079` (`--dependency=afterok:23144078`, `--time=06:00:00`, pending). /work/hdd/bixt had ~995 GB free before the download. Logs: `serving/logs/ipd-download_23144078.out`, `serving/logs/ipd-deepseek-v4-pro_23144079.out`. Not yet seen: the setup_env.sh diff vs Bouchet pins.
* **2026-10-24: Bouchet smoke job `30158459` ran 01:03, FAILED after 8 min: CUDA out of memory in vLLM's warm-up (`profile_run`).** The CUDA-toolkit fix worked (weights loaded in ~4.4 min). Weights = **122.92 GiB per H200** (of 139.8; DP8+EP replicates attention); default `gpu_memory_utilization` 0.9 (125.8 GiB) + warm-up batch `max_num_batched_tokens=8192` didn't fit. Fix in `serving/models/deepseek-v4-pro.sh` (both clusters): `--gpu-memory-utilization 0.95 --max-num-batched-tokens 2048 --max-num-seqs 16` (scheduling only). Fallback if it still OOMs: `--enforce-eager` (no CUDA-graph memory) or TP8+EP instead of DP8 (shards attention). Delta smoke job `23144079` asked to be put on hold (`scontrol hold`) until the fix is pulled there.
* **2026-10-24 Delta:** download `23144078` COMPLETED in 9 min 45 s (verification line not yet seen). Smoke `23144079` FAILED after 13 s: Lmod refuses `cuda/12.9` while Delta's default `cudatoolkit` module is loaded. Fix: `MODULES_UNLOAD=cudatoolkit` in `cluster.delta.env.example`, unloaded by `job_env.sh` before `CUDA_MODULE`. Delta's `serving/cluster.env` must be re-copied from the example (it is untracked, so `git pull` doesn't update it).
* **Bouchet smoke resubmitted with the memory fix: job `30666941`** (2026-10-24 20:36, `--time=04:00:00`; pending `(Resources)` on 10-25).
* **2026-10-24/25 Delta:** smoke `23168463` (both fixes in) loaded weights at ~11 s/shard for 26 shards, then slowed to ~6 min/shard; hit the 120-min health timeout at 50/66 shards (~48 GPU-h spent). CPU read test `23201101`: all 66 files front to back, 8 in parallel, **8 min 40 s (~1.7 GB/s)** → /work/hdd is fine; vLLM's scattered mmap reads by 8 DP ranks are the problem. Fix: `PREWARM_WEIGHTS=1` in Delta job files (serve_and_run.sh reads all safetensors into page cache before starting vLLM; fails early if weights missing) and `--mem=0` (whole ~2 TB node). (Note: `module unload cudatoolkit` prints a harmless notice when sbatch is run from a shell that had already unloaded it; sbatch inherits the submitting shell's modules.)
* **Delta smoke resubmitted with prewarm + memory fix: job `23201395`** (2026-10-25, `--time=04:00:00`).
* **2026-10-26 Bouchet smoke `30666941`: memory fix WORKED** (peak activation 2.5 GiB, CUDA graphs 0.47 GiB, KV cache 4.59 GiB/GPU = 89,607 tokens per DP rank; vLLM's "1.82x concurrency" assumes 49k-token requests, real ones are ~5k prompt + reply, so 4 games/rank fit). Then FAILED: API server hit `VLLM_ENGINE_READY_TIMEOUT_S` (default 600 s) — KV sizing at 00:21, graph capture done 00:35 (~14 min of compilation). Fix: `export VLLM_ENGINE_READY_TIMEOUT_S=7200` (above every HEALTH_TIMEOUT_MIN, so ours is the only limit) in `serving/models/deepseek-v4-pro.sh` and `glm-5.3.sh`. vLLM's own suggestion if more KV wanted: `--kv-cache-memory=9665705984` (9.0 GiB, fully uses the GPU).
* **2026-10-26 decision: no replicates.** Plan = pilot + one main run (20 trials/condition, per design PDF §2), for time (mid-semester, student wants to start writing). Replicates only later and targeted (e.g. borderline conditions), under new experiment names. Student to mention to Quanquan. Bouchet smoke resubmitted after the timeout fix (`--time=02:30:00`; job id not yet recorded).
* **2026-10-27 Delta smoke `23201395`: TIMEOUT.** Prewarm read 66 files in 14.5 min, but vLLM still not healthy after 120 min (cause not diagnosed; likely Lustre client cache doesn't hold 893 GB), then cleanup's unbounded `wait` hung ~1 h 45 min until the 4 h limit (~96 GPU-h; Delta total spent ~150 of 3,000). Fix: cleanup waits ≤60 s, then `kill -9`.
* **2026-10-28: student decided to move to hosted APIs** ("we're wasting time"), reversing "open weights only". Planning in progress; see conversation.
* **2026-10-28 Bouchet smoke `30869640` COMPLETED in 48 min** (first full DeepSeek game on the weights; results not yet reviewed).
* **2026-10-29: student chose OpenRouter APIs for all three models** (reason given: GLM-5.3 too large for the clusters). OpenRouter model list (`/api/v1/models`, 2026-10-29): `deepseek/deepseek-v4-pro` = **V4 Pro 0423 (the April preview) — wrong version**; use `deepseek/deepseek-v4-pro-0813` (hf id `deepseek-ai/DeepSeek-V4-Pro-0813`, $0.66 in / $1.98 out / $0.022 cache per 1M, doubled on weekdays UTC 01-04 and 06-10). `qwen/qwen3.8-max-0902` = Qwen3.8 Max (0902) dated snapshot, $2 / $6 / $0.25 (avoid `-prime`, $4/$12). `z-ai/glm-5.3` = full GLM-5.3 (hf `zai-org/GLM-5.3`; not Flash/FlashX/Prime); listed $0.07 / $1.40, but per-provider prices vary ($1.20/$2.20 Inceptron, $1.54/$4.84 Mistral) → pin the provider. Measured input: ~50.6k tokens per 66-call game.
* **2026-10-31 analysis decisions (student):** (1) **hide the horizon** — the subject is no longer told the game lasts 50 rounds (reverses "horizon known to the subject"; reason: backward induction makes models defect near the end, which would confound the switch). Needs **prompt v2** (no "of 50" in round headers or rules; drop/replace comprehension questions about rounds remaining) — not built yet. (2) GLM labels **both** the `<reasoning>` block and the hidden thinking. (3) **1 pass at temperature 0** (3 passes at temp 0 would be near-identical), validated against ~75 hand labels (Cohen's kappa >= 0.6). (4) **Analyse every round** (2-50; round 1 has no history); no endgame exclusion needed once the horizon is hidden. Ties between imitation and regret go to Future Work (another game, e.g. Stag Hunt). Behavioural vs reasoning-label disagreement is reported as a finding (stated vs revealed strategy).
* **2026-11-01 analysis plan revised (student):** dropped the stated-vs-revealed method (old Method 7). Kept GLM reasoning labels (Method 6, both texts). The evaluator (now Method 7) is the main use of the reasoning and is extended to **unseen opponents**: leave-one-condition-out (build the strategy from 9 conditions, predict the 10th) and fixed-opponent -> switch conditions, plus held-out trials; moves-only vs moves+reasoning. Planning docs (claude.ai): "API Models and Cost Estimate" (https://claude.ai/artifact/11XNaSHmMUFYVj8priK8Pe; ~$380 typical, $210-790 range) and "Data Analysis Methods" (https://claude.ai/artifact/QYZ8bf3Cosp5MWwpAN9obj).
* Whole-node H200 jobs can wait many hours (≈745 jobs pending on 2026-10-17; `scavenge` uses the same busy nodes). Test cheap things on `gpu_devel` first.
* `serving/env_freeze.txt` committed 2026-10-23 (Bouchet env; torch listed as plain `2.13.0`, the PyPI cu130 build). Laptop has NO SSH key (student uses OnDemand/browser shells); scp from laptop fails, so paste file contents instead. Waiting on: YCRC email about 2-node `gpu_b200` jobs (needed for Qwen) — not yet sent as far as we know.

## Open questions (resolve with the student when relevant)

* From the smoke test: actual DeepSeek-0813 size vs H200 memory (download script prints it); whether `reasoning_effort` reaches the model under `--tokenizer-mode deepseek_v4`; thinking is actually returned (`thinking_text` non-empty), how often replies hit `max_tokens` (`finish_reason == "length"`), per-call latency.
* vLLM versions differ (DeepSeek ≥ 0.20, GLM ≥ 0.28, Qwen nightly): possibly separate conda envs per model.
* 2-node jobs on `gpu_b200`: **allowed by Slurm** (2026-10-22: `scontrol show partition gpu_b200` → `MaxNodes=UNLIMITED`; QoS `part_gpu_b200` confirmed: `MaxTRESPU gres/gpu=16`, no per-job TRES/node limit, `MaxWall 2-00:00:00` → a 2-node, 16-GPU job fits exactly, and no other B200 job of the student's can run alongside it). Request as `--nodes=2 --gpus-per-node=b200:8` (YCRC docs: `--constraint` GPU-type selection is unreliable across nodes). Remaining YCRC questions: inter-node network for vLLM across 2 B200 nodes, and a **reservation** (2 whole B200 nodes free at once will be the real wait, worsened by the group's fair-share penalty). Compute nodes DO have internet; conda self-install works.
* Bouchet env (built 2026-10-16, `$HOME/envs/ipd`): vLLM 0.31.0, torch 2.13.0+cu130. Meets DeepSeek (≥0.20) and GLM (≥0.28); Qwen recipe asks for nightly — check when we get there. cu130 needs a CUDA-13-capable driver on the GPU nodes: check `nvidia-smi` output at the top of the first GPU job log. All 163 tests pass on Bouchet; mock smoke game completes.
* **Intermittent "Disk quota exceeded" (errno 122) on Bouchet storage** (2026-10-16, 3 times: conda unpack; HF download after 41 GB; HF download at file creation). Diagnosed as NOT a real limit: live `df -h`/`df -i` on the mounts (which report the group's own quota) showed scratch 4.2/10 T and 14% of 15M inodes; `quota -s` none; creating 3,000 files and 50 MB writes succeed; conda succeeded on retry. Likely a storage-side glitch (mounts resolve to different server IPs). Mitigation: `setup_env.sh` caches in scratch and refuses half-built envs; `download_model.sh` auto-retries (resumable). Contact YCRC only if retries keep failing (evidence above + first error lines).
* Group project storage is at ~81% of its 5M-file limit (2026-10-17): keep big file trees (envs, caches) out of project.
* `serving/env_freeze.txt` (exact package versions, for Methods): committed 2026-10-23.
* "Scratch account": taken to mean scratch *storage* for weights; if a Slurm `--account` is needed, pass it on the `sbatch` command line.

## Notes for later stages (don't build yet)

* Classifier: GLM-5.3 labels reasoning traces for rounds 16–45, 3-way rubric (opponent's recent moves / own score history / neither), 3 passes at temperature 0, majority vote, joined back by `(game_id, round_number)`. Validate against ~75 hand labels; Cohen's kappa ≥ 0.6 before trusting at scale.
* Evaluator: split games into discovery and validation by `game_id`. GLM reads discovery games and writes the inferred strategy as Python code, which is frozen and hashed before validation, then loaded as a `game/` Strategy to predict held-out moves. Score against baselines (always-defect, copy opponent's last move, the fitted formal models) and focus on post-switch rounds. Run two conditions: moves only vs moves plus reasoning traces. Sanity check: the evaluator should recover known scripted strategies.
* Analysis (design PDF §6): imitation logistic regression, FTPL softmax with fitted τ, leave-one-trial-out CV, fixed-heuristic interaction test, optional SFEM. Caveats: in `TFT_AD` and `GRIM_AD` the post-switch opponent never cooperates, so the imitation regression's opponent-cooperated term is unidentifiable there. The known 50-round horizon invites endgame defection in rounds 46–50; drop or model the endgame separately.
* Possible extensions: stateful/conversational context as a manipulated factor, LLM-vs-LLM games (two `LLMAgent`s), Stag Hunt / Matching Pennies (new payoff matrix + prompt version), same-weights thinking-mode toggle.
