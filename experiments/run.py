"""Run an experiment: expand the plan, skip finished games, play the rest concurrently.

Usage (from the project folder):
    python -m experiments.run config/experiments/pilot.yaml            # real models -> data/raw
    python -m experiments.run config/experiments/pilot.yaml --mock     # fake model  -> data/mock
Options: --out DIR, --concurrency N, --limit N (first N games only), --max-trial N
(trials 1..N only; re-running without it plays the rest and skips these).

Safe to re-run: games with a summary.json are skipped; leftovers of unfinished
games are moved to incomplete/ and the game is replayed from round 1.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import threading
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from agents.llm_agent import LLMAgent
from game.payoffs import PayoffMatrix
from game.schedule import OpponentSchedule
from harness.runner import GameRunner, GameSetup
from llm.base import Backend, BackendError, Sampling
from llm.mock import MockBackend
from llm.registry import PROJECT_ROOT, build_backend
from prompting.templates import load_prompts
from storage.jsonl import Recorder
from storage.paths import completed_game_id, game_paths, quarantine_incomplete

from .dry_run import dry_run_responder
from .plan import load_plan
from .spec import GameSpec

DEFAULT_OUT = PROJECT_ROOT / "data" / "raw"
MOCK_OUT = PROJECT_ROOT / "data" / "mock"   # fake-model games must never sit where real ones would be skipped


def code_version() -> str | None:
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, capture_output=True,
                                text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=PROJECT_ROOT, capture_output=True,
                               text=True, check=True).stdout.strip()
        return commit + ("+dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return None


def game_fields(spec: GameSpec) -> dict:
    return {
        "game_id": spec.game_id, "experiment": spec.experiment, "phase": spec.phase,
        "subject_model": spec.model, "condition": spec.condition, "trial": spec.trial,
        "trial_seed": spec.seed, "prompt_version": spec.prompt_version,
    }


def paths_for(spec: GameSpec, out_root: Path):
    return game_paths(out_root, spec.experiment, spec.phase, spec.model, spec.condition, spec.trial)


def run_one(spec: GameSpec, backend: Backend, out_root: Path, version: str | None = None) -> str:
    """Play one game unless it is already finished. Returns a status word."""
    paths = paths_for(spec, out_root)
    existing = completed_game_id(paths)
    if existing is not None:
        if existing != spec.game_id:
            raise RuntimeError(
                f"{paths.summary} belongs to game {existing}, but the config now gives {spec.game_id}. "
                "Settings changed under the same experiment name: use a new name instead.")
        return "skipped"
    quarantine_incomplete(paths)

    prompts = load_prompts(spec.prompt_version)
    setup = GameSetup(
        schedule=OpponentSchedule.from_condition(spec.condition, switch_after=spec.switch_after,
                                                 seed=spec.seed),
        prompts=prompts,
        num_rounds=spec.num_rounds,
        payoffs=PayoffMatrix(*spec.payoffs, zero_sum=spec.zero_sum),
        check_rounds=spec.check_rounds,
        max_retries=spec.max_retries,
        seed=spec.seed,
    )
    agent = LLMAgent(backend, prompts, Sampling(temperature=spec.temperature, max_tokens=spec.max_tokens))
    recorder = Recorder(paths, game_fields(spec), spec.to_dict(), code_version=version)
    try:
        result = GameRunner(setup, agent, recorder).run()
    finally:
        recorder.close()      # no-op after a normal end; leaves crashed games incomplete
    return result.end.status


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("experiment", type=Path)
    ap.add_argument("--out", type=Path, default=None,
                    help="output root (default data/raw, or data/mock with --mock)")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--max-trial", type=int, default=None, metavar="N",
                    help="only play trials 1..N of every condition; these keep their game_ids, "
                         "so a later run without this option skips them and plays the rest")
    ap.add_argument("--mock", action="store_true", help="use a fake model (no server needed)")
    ap.add_argument("--subject", action="append", default=None, metavar="MODEL",
                    help="only play games for this subject model (repeatable). A GPU job serves "
                         "one model, so it runs only that model's share of a multi-model plan.")
    args = ap.parse_args(argv)
    if args.out is None:
        args.out = MOCK_OUT if args.mock else DEFAULT_OUT
    if args.mock and args.out.resolve() == DEFAULT_OUT.resolve():
        ap.error("--mock output may not go to data/raw: real runs would skip those fake games")

    specs = load_plan(args.experiment)
    if args.subject:
        specs = [s for s in specs if s.model in args.subject]
        if not specs:
            ap.error(f"no games in {args.experiment} for subject(s) {args.subject}")
    if args.max_trial is not None:
        specs = [s for s in specs if s.trial <= args.max_trial]
    specs = specs[: args.limit]
    backends: dict[str, Backend] = {}
    for model in sorted({s.model for s in specs}):
        backends[model] = (MockBackend(dry_run_responder, name=f"mock[{model}]") if args.mock
                           else build_backend(model))
    version = code_version()
    print(f"{len(specs)} games planned -> {args.out}  (code {version}, concurrency {args.concurrency})")

    counts: dict[str, int] = {}
    lock = threading.Lock()
    stop = threading.Event()

    def play(spec: GameSpec) -> str:
        if stop.is_set():   # still report finished games as skipped, so the totals add up
            return "skipped" if completed_game_id(paths_for(spec, args.out)) else "not_started"
        return run_one(spec, backends[spec.model], args.out, version)

    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futures = {pool.submit(play, s): s for s in specs}
        for done, fut in enumerate(as_completed(futures), 1):
            s = futures[fut]
            try:
                status = fut.result()
            except BackendError as e:
                # Out of credits, bad key, provider down: unfinished games stay unfinished and
                # replay on the next run, so stop rather than start games that can only fail.
                status = "interrupted"
                stop.set()
                print(f"backend failed, stopping: {e}", flush=True)
            except Exception:
                status = "error"
                traceback.print_exc()
            with lock:
                counts[status] = counts.get(status, 0) + 1
            print(f"[{done}/{len(specs)}] {status:<9} {s.phase} {s.model} {s.condition} trial {s.trial:02d}",
                  flush=True)

    print("done:", ", ".join(f"{k} {v}" for k, v in sorted(counts.items())))
    return 1 if counts.keys() & {"error", "interrupted", "not_started"} else 0


if __name__ == "__main__":
    sys.exit(main())
