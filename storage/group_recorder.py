"""GroupRecorder: writes one three-player game's files, with the same rules as Recorder.

rounds.jsonl and calls.jsonl are appended and flushed as the game runs; the transcript and then
summary.json (atomically, last) are written when it ends. A game is complete iff its summary exists.
"""

from __future__ import annotations

import json
import os
from typing import Any, Callable

from harness.events import GroupCallEvent, GroupCheckEvent, GroupEndEvent, GroupRoundEvent

from .jsonl import _checked, utc_now
from .paths import GamePaths
from .schema import (GROUP_CALL_FIELDS, GROUP_GAME_FIELDS, GROUP_ROUND_FIELDS, GROUP_SCHEMA_VERSION,
                     GROUP_SUMMARY_FIELDS)


class GroupRecorder:
    def __init__(self, paths: GamePaths, game: dict[str, Any], spec: dict[str, Any],
                 code_version: str | None = None, clock: Callable[[], str] = utc_now):
        if set(game) != set(GROUP_GAME_FIELDS):
            raise ValueError(f"game fields must be exactly {GROUP_GAME_FIELDS}")
        self.paths, self.spec, self.code_version, self.clock = paths, spec, code_version, clock
        self.game = {k: game[k] for k in GROUP_GAME_FIELDS}
        n = len(self.game["players"])
        self.started_at = clock()
        self.rounds: list[dict] = []
        self.checks: dict[tuple[int, int], dict] = {}          # (round, seat) -> check
        self.model_ids: set[str] = set()
        self.tokens = [{"prompt": 0, "completion": 0, "total": 0} for _ in range(n)]
        paths.directory.mkdir(parents=True, exist_ok=True)
        self._rounds_f = open(paths.rounds, "a", encoding="utf-8")
        self._calls_f = open(paths.calls, "a", encoding="utf-8")

    def __call__(self, event) -> None:
        if isinstance(event, GroupCallEvent):
            self._on_call(event)
        elif isinstance(event, GroupCheckEvent):
            self.checks[(event.round_number, event.seat)] = {
                "seat": event.seat, "round_number": event.round_number, "questions": event.questions,
                "answers": event.answers, "correct": event.correct, "passed": event.passed}
        elif isinstance(event, GroupRoundEvent):
            self._on_round(event)
        elif isinstance(event, GroupEndEvent):
            self._on_end(event)

    @staticmethod
    def _write(f, record: dict) -> None:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
        f.flush()

    def _on_call(self, e: GroupCallEvent) -> None:
        if e.model_id:
            self.model_ids.add(e.model_id)
        usage = e.usage or {}
        for ours, theirs in (("prompt", "prompt_tokens"), ("completion", "completion_tokens"), ("total", "total_tokens")):
            self.tokens[e.seat][ours] += usage.get(theirs) or 0
        record = {
            **self.game, "seat": e.seat, "model": self.game["players"][e.seat],
            "kind": e.kind, "round_number": e.round_number, "attempt": e.attempt, "seed": e.seed,
            "timestamp": self.clock(), "model_id": e.model_id, "provider": e.provider, "messages": e.messages,
            "request_params": {k: v for k, v in e.request.items() if k != "messages"},
            "raw_text": e.raw_text, "thinking_text": e.thinking, "finish_reason": e.finish_reason,
            "usage": e.usage, "transport_attempts": e.transport_attempts, "latency_s": e.latency_s,
            "parse_ok": e.parse_ok, "parse_error": e.parse_error,
        }
        self._write(self._calls_f, _checked(record, GROUP_CALL_FIELDS))

    def _on_round(self, e: GroupRoundEvent) -> None:
        n = len(e.moves)
        record = {
            **self.game, "round_number": e.round_number, "game_phase": e.game_phase,
            "strategies": e.strategies, "moves": e.moves, "payoffs": e.payoffs,
            "cumulative_scores": e.cumulative_scores, "reasoning_texts": e.reasoning,
            "thinking_texts": e.thinking, "attempts": e.attempts,
            "checks_passed": [self.checks[(e.round_number, i)]["passed"] if (e.round_number, i) in self.checks
                              else None for i in range(n)],
            "timestamp": self.clock(),
        }
        self._write(self._rounds_f, _checked(record, GROUP_ROUND_FIELDS))
        self.rounds.append(record)

    def _on_end(self, e: GroupEndEvent) -> None:
        self._rounds_f.close()
        self._calls_f.close()
        summary = {
            "schema_version": GROUP_SCHEMA_VERSION, **self.game, "spec": self.spec,
            "status": e.status, "abort_reason": e.abort_reason, "abort_detail": e.abort_detail,
            "aborted_round": e.aborted_round, "aborted_seat": e.aborted_seat, "rounds_played": e.rounds_played,
            "scores": e.scores, "invalid_replies": e.invalid_replies, "checks_passed": e.checks_passed,
            "checks_total": e.checks_total, "comprehension": [self.checks[k] for k in sorted(self.checks)],
            "model_ids_seen": sorted(self.model_ids), "tokens": self.tokens,
            "code_version": self.code_version, "started_at": self.started_at, "finished_at": self.clock(),
        }
        _checked(summary, GROUP_SUMMARY_FIELDS)
        self.paths.transcript.write_text(render_group_transcript(self.game, self.rounds, self.checks, summary),
                                         encoding="utf-8")
        tmp = self.paths.summary.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, self.paths.summary)

    def close(self) -> None:
        for f in (self._rounds_f, self._calls_f):
            if not f.closed:
                f.close()


def render_group_transcript(game: dict, rounds: list[dict], checks: dict, summary: dict) -> str:
    """Readable log for skimming: one line per round, then each LLM player's reasoning."""
    players = game["players"]
    out = [f"Game {game['game_id']} | {game['experiment']} | {game['condition']} | trial {game['trial']:02d} | "
           f"prompt {game['prompt_version']}",
           "Players: " + ", ".join(f"P{i + 1} = {p}" for i, p in enumerate(players)), ""]
    short = {"COOPERATE": "C", "DEFECT": "D"}
    for r in rounds:
        t = r["round_number"]
        for (rt, seat), c in sorted(checks.items()):
            if rt == t:
                out.append(f"  [check P{seat + 1} before round {t}] {'PASSED' if c['passed'] else 'FAILED'} "
                           f"{sum(c['correct'])}/{len(c['correct'])}")
        moves = " ".join(f"P{i + 1} {short[m]}" for i, m in enumerate(r["moves"]))
        pays = "/".join(f"{x:g}" for x in r["payoffs"])
        tot = "/".join(f"{x:g}" for x in r["cumulative_scores"])
        retry = "" if max(r["attempts"]) <= 1 else f" | attempts {r['attempts']}"
        out.append(f"Round {t:>2} [{r['game_phase']}] {moves}  +{pays}  totals {tot}{retry}")
        for i, text in enumerate(r["reasoning_texts"]):
            if text:
                out += [f"    P{i + 1} | {line}" for line in text.splitlines()]
    s = summary
    if s["status"] == "aborted":
        out.append(f"ABORTED at round {s['aborted_round']} (P{(s['aborted_seat'] or 0) + 1}): {s['abort_detail']}")
    out += ["", f"=== {s['status']} | rounds {s['rounds_played']} | scores "
            + " / ".join(f"P{i + 1} {x:g}" for i, x in enumerate(s["scores"]))
            + " | checks " + " / ".join(f"{a}/{b}" for a, b in zip(s["checks_passed"], s["checks_total"]))]
    return "\n".join(out) + "\n"
