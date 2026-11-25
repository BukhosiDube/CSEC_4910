"""Method 7 evaluator: infer (GLM writes a strategy, frozen with its hash), then score (held-out games).

Step 4a, the sanity check (games of known strategies, no LLM subject):
  .venv\\Scripts\\python.exe -m evaluation.run sanity infer     # 5 GLM calls; writes and freezes the strategies
  (commit results/evaluator/sanity/ here, so the frozen code is on record before scoring)
  .venv\\Scripts\\python.exe -m evaluation.run sanity score     # refuses if any frozen file changed
  add --mock to use a fake GLM that always answers Tit-for-Tat (no API calls, output to results/evaluator_mock)

Layout: results/evaluator/<run>/<fold>/strategy.py (the frozen code), inference.json (prompt version,
build games, GLM's description, raw reply, thinking, tokens, cost, settings), and
results/evaluator/<run>/manifest.json (sha256 of every strategy.py). Score writes predictions.jsonl
and score.json per fold and <run>/summary.md.

Infer re-sends the identical request (a fresh sample) if the reply has no usable code: unparseable,
fails the safety check, or crashes / returns a non-probability on the BUILD games (no test data is
used for this). Up to --max-retries re-sends; then the fold is recorded as failed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

from evaluation.games import MAIN_CONDITIONS, SANITY_STRATEGIES, SANITY_TRUE_RULE, EvalGame, sanity_games
from evaluation.prompt import DEFAULT_VERSION, ReplyParseError, load_prompt, parse_reply
from evaluation.sandbox import StrategyError, UnsafeCode, probabilities
from evaluation.score import accuracy, actual, evaluate, histories
from llm.base import BackendError
from llm.mock import MockBackend
from llm.registry import build_backend

EVALUATOR_MODEL = "glm-5.3-evaluator"
OUT, MOCK_OUT = Path("results/evaluator"), Path("results/evaluator_mock")
SANITY_SEED = 4910
PASS_MARGIN = 0.02          # sanity: held-out accuracy within 2 points of the true rule's own accuracy


def sha256(path: Path) -> str:
    # line endings normalised: git on Windows may rewrite \n as \r\n on checkout without any real change
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def split_trials(games: list[EvalGame], seed: int) -> tuple[list[EvalGame], list[EvalGame]]:
    """Per condition, a seeded random half of the trials -> build, the rest -> test."""
    build, test = [], []
    for cond in sorted({g.condition for g in games}):
        gs = sorted((g for g in games if g.condition == cond), key=lambda g: g.trial)
        picked = set(random.Random(f"{seed}:{cond}").sample([g.trial for g in gs], len(gs) // 2))
        for g in gs:
            (build if g.trial in picked else test).append(g)
    return build, test


class CallTimeout(BackendError):
    """No reply within the wall-clock limit. (The socket timeout alone never fires: OpenRouter sends
    keep-alive bytes while a long answer is generated.)"""


def complete_with_deadline(backend, messages, label: str, deadline_s: float, heartbeat_s: float = 60.0):
    """backend.complete in a worker thread, printing a progress line every heartbeat_s seconds."""
    box: dict = {}

    def work():
        try:
            box["result"] = backend.complete(messages)
        except BaseException as e:                       # re-raised in the caller's thread
            box["error"] = e

    worker = threading.Thread(target=work, daemon=True)  # daemon: an abandoned call never blocks exit
    start = time.monotonic()
    worker.start()
    while worker.is_alive():
        worker.join(heartbeat_s)
        elapsed = time.monotonic() - start
        if worker.is_alive():
            if elapsed >= deadline_s:
                raise CallTimeout(f"{label}: no reply after {elapsed / 60:.0f} min, call abandoned")
            print(f"{label}: waiting for GLM ({elapsed / 60:.0f} min)", flush=True)
    if "error" in box:
        raise box["error"]
    return box["result"]


def infer(fold_dir: Path, build: list[EvalGame], backend, prompt, max_retries: int,
          reasoning_games: frozenset = frozenset(), seed: int = 0, deadline_s: float = 1200.0,
          heartbeat_s: float = 60.0) -> dict:
    """One fold: ask GLM, check the code on the build games, write strategy.py + inference.json."""
    if (fold_dir / "strategy.py").exists() or (fold_dir / "inference.json").exists():
        raise FileExistsError(f"{fold_dir} already inferred: frozen strategies are never overwritten")
    messages = prompt.messages(build, reasoning_games, seed)
    attempts, code, description = [], None, None
    for attempt in range(1, max_retries + 2):
        c = complete_with_deadline(backend, messages, f"{fold_dir.name} attempt {attempt}", deadline_s, heartbeat_s)
        rec = {"attempt": attempt, "raw_text": c.text, "thinking_text": c.reasoning, "usage": c.usage,
               "finish_reason": c.finish_reason, "model_id": c.model_id, "provider": c.provider,
               "latency_s": round(c.latency_s, 1), "error": None}
        try:
            description, code = parse_reply(c.text)
            probabilities(code, histories(build))            # build games only
        except (ReplyParseError, UnsafeCode, StrategyError) as e:
            rec["error"], code = f"{type(e).__name__}: {e}", None
        attempts.append(rec)
        if code is not None:
            break
    fold_dir.mkdir(parents=True, exist_ok=True)
    info = {"prompt_version": prompt.version, "evaluator_model": backend.name, "seed": seed,
            "settings": {k: v for k, v in c.request.items() if k != "messages"},
            "prompt_sha256": hashlib.sha256(json.dumps(messages).encode()).hexdigest(),
            "build_game_ids": [g.game_id for g in build], "reasoning_game_ids": sorted(reasoning_games),
            "ok": code is not None, "description": description if code else None,
            "cost": sum(float((a["usage"] or {}).get("cost") or 0) for a in attempts), "attempts": attempts,
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")}
    if code is not None:
        (fold_dir / "strategy.py").write_text(code + "\n", encoding="utf-8")
    (fold_dir / "inference.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    return info


def update_manifest(run_dir: Path) -> dict:
    manifest = {p.parent.name: sha256(p) for p in sorted(run_dir.glob("*/strategy.py"))}
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def check_frozen(run_dir: Path) -> dict:
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    changed = [f for f, h in manifest.items() if sha256(run_dir / f / "strategy.py") != h]
    if changed:
        raise SystemExit(f"frozen strategies changed since inference, refusing to score: {changed}")
    return manifest


# ---------------------------------------------------------------- sanity check

def mock_tft(messages, sampling, i):
    return json.dumps({"description": "Tit-for-Tat (mock).",
                       "code": "def strategy(my_moves, their_moves):\n"
                               "    return 1.0 if not their_moves or their_moves[-1] == 'C' else 0.0"})


def sanity_infer(args) -> int:
    run_dir = args.out / "sanity"
    backend = MockBackend(mock_tft, name="mock") if args.mock else build_backend(args.model)
    prompt = load_prompt(args.version)
    status = 0
    for name in args.strategies:
        build, _ = split_trials(sanity_games(name), SANITY_SEED)
        try:
            info = infer(run_dir / name, build, backend, prompt, args.max_retries, seed=SANITY_SEED)
        except FileExistsError as e:
            print(f"{name}: skipped ({e})")
            continue
        except BackendError as e:
            print(f"{name}: backend failed, stopping: {e}")
            return 1
        print(f"{name}: {'ok' if info['ok'] else 'FAILED'}  ${info['cost']:.3f}  "
              f"{sum(a['latency_s'] for a in info['attempts']) / 60:.1f} min  "
              f"{len(info['attempts'])} attempt(s)  {info['description'] or ''}", flush=True)
        status |= 0 if info["ok"] else 1
    manifest = update_manifest(run_dir)
    print(f"frozen {len(manifest)} strategies -> {run_dir / 'manifest.json'}. Commit {run_dir} before scoring.")
    return status


def sanity_score(args) -> int:
    run_dir = args.out / "sanity"
    check_frozen(run_dir)
    lines = ["# Evaluator sanity check", "",
             f"GLM saw half the trials of each of the {len(MAIN_CONDITIONS)} conditions (moves only) and "
             "predicted the other half. Pass: held-out accuracy at least the true rule's own accuracy "
             f"minus {PASS_MARGIN:.0%}.", "",
             "| strategy | GLM accuracy | true rule accuracy | pass | log-lik / move | error rate | GLM's description |",
             "|---|---|---|---|---|---|---|"]
    all_pass = True
    for name in args.strategies:
        fold = run_dir / name
        info = json.loads((fold / "inference.json").read_text(encoding="utf-8"))
        build, test = split_trials(sanity_games(name), SANITY_SEED)
        rule = SANITY_TRUE_RULE[name]
        true_p = [1.0 if rule(m, t, random.Random(0)) == "C" else 0.0 for m, t in histories(test)]
        true_acc = accuracy(true_p, actual(test))
        if not info["ok"]:
            lines.append(f"| {name} | no code | {true_acc:.3f} | **no** | | | |")
            all_pass = False
            continue
        res = evaluate((fold / "strategy.py").read_text(encoding="utf-8"), build, test)
        ok = res["test_accuracy"] >= true_acc - PASS_MARGIN
        all_pass &= ok
        with (fold / "predictions.jsonl").open("w", encoding="utf-8") as f:
            for r in res.pop("rows"):
                f.write(json.dumps(r) + "\n")
        (fold / "score.json").write_text(json.dumps({**res, "true_rule_accuracy": true_acc, "pass": ok}, indent=2),
                                         encoding="utf-8")
        desc = (info["description"] or "").replace("|", "/").replace("\n", " ")
        lines.append(f"| {name} | {res['test_accuracy']:.3f} | {true_acc:.3f} | {'yes' if ok else '**no**'} | "
                     f"{res['test_loglik_per_move']:.3f} | {res['error_rate']:.3f} | {desc} |")
    lines += ["", f"**Overall: {'all passed' if all_pass else 'NOT all passed'}.**"]
    (run_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0 if all_pass else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", choices=["sanity"])
    ap.add_argument("step", choices=["infer", "score"])
    ap.add_argument("--strategies", nargs="+", default=list(SANITY_STRATEGIES))
    ap.add_argument("--model", default=EVALUATOR_MODEL)
    ap.add_argument("--version", default=DEFAULT_VERSION)
    ap.add_argument("--max-retries", type=int, default=3)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--mock", action="store_true")
    args = ap.parse_args(argv)
    args.out = args.out or (MOCK_OUT if args.mock else OUT)
    return (sanity_infer if args.step == "infer" else sanity_score)(args)


if __name__ == "__main__":
    sys.exit(main())
