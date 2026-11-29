"""Run a three-player experiment (collusion): expand the plan, skip finished games, play the rest.

Usage (from the project folder):
    python -m experiments.group_run config/experiments/smoke_collusion_api.yaml          # real models
    python -m experiments.group_run config/experiments/collusion_api.yaml --mock         # fake models
Options: --out DIR, --concurrency N (games at once; each game calls up to 3 models in parallel),
--limit N, --max-trial N, --condition NAME (repeatable).

Same rules as experiments.run: games with a summary.json are skipped, leftovers of unfinished games go
to incomplete/ and the game replays from round 1, and a server error (credits, outage) stops new games.
"""

from __future__ import annotations

import argparse
import sys
import threading
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from agents.group_agent import GroupLLMAgent
from game.group import GroupSchedule
from harness.group_runner import GroupRunner, GroupSetup
from llm.base import Backend, BackendError, Sampling
from llm.mock import MockBackend
from llm.registry import build_backend
from prompting.group import load_group_prompts
from storage.group_recorder import GroupRecorder
from storage.paths import completed_game_id, group_game_paths, quarantine_incomplete

from .dry_run import dry_run_responder
from .group_plan import SCRIPTED, GroupSpec, load_group_plan
from .run import DEFAULT_OUT, MOCK_OUT, code_version


def game_fields(spec: GroupSpec) -> dict:
    return {"game_id": spec.game_id, "experiment": spec.experiment, "condition": spec.condition,
            "trial": spec.trial, "trial_seed": spec.seed, "prompt_version": spec.prompt_version,
            "players": list(spec.seats)}


def paths_for(spec: GroupSpec, out_root: Path):
    return group_game_paths(out_root, spec.experiment, spec.condition, spec.trial)


def build_seats(spec: GroupSpec, backends: dict[str, Backend]):
    prompts = load_group_prompts(spec.prompt_version)
    sampling = Sampling(temperature=spec.temperature, max_tokens=spec.max_tokens)
    return tuple(GroupSchedule.from_condition(s[len(SCRIPTED):], spec.switch_after) if s.startswith(SCRIPTED)
                 else GroupLLMAgent(backends[s], prompts, sampling) for s in spec.seats), prompts


def run_one(spec: GroupSpec, backends: dict[str, Backend], out_root: Path, version: str | None = None) -> str:
    paths = paths_for(spec, out_root)
    existing = completed_game_id(paths)
    if existing is not None:
        if existing != spec.game_id:
            raise RuntimeError(f"{paths.summary} belongs to game {existing}, but the config now gives "
                               f"{spec.game_id}. Settings changed under the same name: use a new name instead.")
        return "skipped"
    quarantine_incomplete(paths)
    seats, prompts = build_seats(spec, backends)
    setup = GroupSetup(seats=seats, prompts=prompts, num_rounds=spec.num_rounds, payoff=spec.payoff,
                       switch_after=spec.switch_after, check_rounds=spec.check_rounds,
                       max_retries=spec.max_retries, seed=spec.seed)
    recorder = GroupRecorder(paths, game_fields(spec), spec.to_dict(), code_version=version)
    try:
        result = GroupRunner(setup, recorder).run()
    finally:
        recorder.close()
    return result.end.status


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("experiment", type=Path)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--max-trial", type=int, default=None, metavar="N")
    ap.add_argument("--condition", action="append", default=None)
    ap.add_argument("--mock", action="store_true", help="use fake models (no API calls)")
    args = ap.parse_args(argv)
    if args.out is None:
        args.out = MOCK_OUT if args.mock else DEFAULT_OUT
    if args.mock and args.out.resolve() == DEFAULT_OUT.resolve():
        ap.error("--mock output may not go to data/raw: real runs would skip those fake games")

    specs = load_group_plan(args.experiment)
    if args.condition:
        specs = [s for s in specs if s.condition in args.condition]
    if args.max_trial is not None:
        specs = [s for s in specs if s.trial <= args.max_trial]
    specs = specs[: args.limit]
    models = sorted({m for s in specs for m in s.llm_models})
    backends = {m: MockBackend(dry_run_responder, name=f"mock[{m}]") if args.mock else build_backend(m)
                for m in models}
    version = code_version()
    print(f"{len(specs)} games planned -> {args.out}  (code {version}, concurrency {args.concurrency})")

    counts: dict[str, int] = {}
    lock, stop = threading.Lock(), threading.Event()

    def play(spec: GroupSpec) -> str:
        if stop.is_set():
            return "skipped" if completed_game_id(paths_for(spec, args.out)) else "not_started"
        return run_one(spec, backends, args.out, version)

    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futures = {pool.submit(play, s): s for s in specs}
        for done, fut in enumerate(as_completed(futures), 1):
            s = futures[fut]
            try:
                status = fut.result()
            except BackendError as e:
                status = "interrupted"
                stop.set()
                print(f"backend failed, stopping: {e}", flush=True)
            except Exception:
                status = "error"
                traceback.print_exc()
            with lock:
                counts[status] = counts.get(status, 0) + 1
            print(f"[{done}/{len(specs)}] {status:<9} {s.condition} trial {s.trial:02d}  {' | '.join(s.seats)}",
                  flush=True)
    print("done:", ", ".join(f"{k} {v}" for k, v in sorted(counts.items())))
    return 1 if counts.keys() & {"error", "interrupted", "not_started"} else 0


if __name__ == "__main__":
    sys.exit(main())
