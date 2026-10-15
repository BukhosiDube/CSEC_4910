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

* Subjects: DeepSeek V4 Pro (1.6T total / 49B active MoE, ~865 GB weights, MIT) and Qwen3.8 Max (2.4T / 95B active, ~2.4 TB at FP8, open weights are text-only).
* Classifier and evaluator: GLM-5.3 (~753B / ~40B active; download the FP8 weights, ~750 GB; custom license).
* Smoke-test model: `deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B` (~3.5 GB). Only for testing the pipeline. Never used for results.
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
serving/       model-running adapter, cluster side: Slurm scripts only, no Python logic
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
6. Cluster: Slurm job script for Bouchet, then a one-game pilot with the 1.5B smoke-test model, then real DeepSeek V4 Pro.

## Cluster: Yale Bouchet (YCRC) — confirmed

(The design PDF's notes mention NCSA Delta via NSF ACCESS; the student confirmed Bouchet is the cluster.)

* Slurm. GPU partition `gpu_h200`: 9 nodes, 8× H200 (141 GB each, ~1.1 TB per node), 48 CPUs, ~2 TB RAM per node, 2-day max walltime. Request GPUs explicitly, e.g. `--gpus=h200:8`. `gpu_devel` (6-hour limit) includes one H200 node, good for first tests.
* Storage: home 125 GiB; project 4 TiB per group (backed up); scratch 10 TiB per group, purged after 30 days. Model weights and results go in project, not scratch. `mydirectories` shows the paths.
* Serving plan: vLLM (OpenAI-compatible server), `--tensor-parallel-size 8` on one H200 node for DeepSeek V4 Pro and GLM-5.3. Job flow: start server → poll `/health` → write endpoint file → run games with high concurrency → shut down.
* Docs: https://docs.ycrc.yale.edu/clusters/bouchet/

## Open questions (resolve with the student when relevant)

* Step 2: history-line contents (own payoff only, or both payoffs + running totals), comprehension-check question set and cadence.
* Step 2/3: max tokens for subjects.
* Step 5: final log schema.
* Qwen3.8 Max needs ~3 H200 nodes. Does Bouchet allow multi-node `gpu_h200` jobs? If not, fall back to Alibaba's API (the API version is not identical to the open weights; note that in Methods).
* Is Apptainer/containers available on Bouchet, or do we install vLLM in a Python env?
* Do Bouchet compute nodes have internet access (for Hugging Face downloads)?
* Does the installed vLLM version support the DeepSeek V4 and GLM-5.3 architectures?

## Notes for later stages (don't build yet)

* Classifier: GLM-5.3 labels reasoning traces for rounds 16–45, 3-way rubric (opponent's recent moves / own score history / neither), 3 passes at temperature 0, majority vote, joined back by `(game_id, round_number)`. Validate against ~75 hand labels; Cohen's kappa ≥ 0.6 before trusting at scale.
* Evaluator: split games into discovery and validation by `game_id`. GLM reads discovery games and writes the inferred strategy as Python code, which is frozen and hashed before validation, then loaded as a `game/` Strategy to predict held-out moves. Score against baselines (always-defect, copy opponent's last move, the fitted formal models) and focus on post-switch rounds. Run two conditions: moves only vs moves plus reasoning traces. Sanity check: the evaluator should recover known scripted strategies.
* Analysis (design PDF §6): imitation logistic regression, FTPL softmax with fitted τ, leave-one-trial-out CV, fixed-heuristic interaction test, optional SFEM. Caveats: in `TFT_AD` and `GRIM_AD` the post-switch opponent never cooperates, so the imitation regression's opponent-cooperated term is unidentifiable there. The known 50-round horizon invites endgame defection in rounds 46–50; drop or model the endgame separately.
* Possible extensions: stateful/conversational context as a manipulated factor, LLM-vs-LLM games (two `LLMAgent`s), Stag Hunt / Matching Pennies (new payoff matrix + prompt version), same-weights thinking-mode toggle.
