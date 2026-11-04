"""Recorder: subscribes to harness events and writes one game's files.

rounds.jsonl and calls.jsonl are appended and flushed as the game runs, so a
crash leaves evidence behind. The transcript and then summary.json are written
when the game ends; the summary goes last, atomically, because its existence
is what marks the game complete.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from typing import Any, Callable

from harness.events import CallEvent, CheckEvent, Event, GameEndEvent, RoundEvent

from .paths import GamePaths
from .schema import CALL_FIELDS, GAME_FIELDS, ROUND_FIELDS, SCHEMA_VERSION, SUMMARY_FIELDS
from .transcript import render_transcript


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _checked(record: dict[str, Any], fields: tuple[str, ...]) -> dict[str, Any]:
    if tuple(record) != fields:
        missing, extra = set(fields) - set(record), set(record) - set(fields)
        raise AssertionError(f"record does not match schema: missing {missing}, extra {extra}")
    return record


class Recorder:
    def __init__(self, paths: GamePaths, game: dict[str, Any], spec: dict[str, Any],
                 code_version: str | None = None, clock: Callable[[], str] = utc_now):
        if set(game) != set(GAME_FIELDS):
            raise ValueError(f"game fields must be exactly {GAME_FIELDS}")
        self.paths = paths
        self.game = {k: game[k] for k in GAME_FIELDS}
        self.spec = spec
        self.code_version = code_version
        self.clock = clock
        self.started_at = clock()
        self.rounds: list[dict] = []
        self.checks: dict[int, dict] = {}
        self.model_ids: set[str] = set()
        self.tokens = {"prompt": 0, "completion": 0, "total": 0}
        paths.directory.mkdir(parents=True, exist_ok=True)
        self._rounds_f = open(paths.rounds, "a", encoding="utf-8")
        self._calls_f = open(paths.calls, "a", encoding="utf-8")

    def __call__(self, event: Event) -> None:
        if isinstance(event, CallEvent):
            self._on_call(event)
        elif isinstance(event, CheckEvent):
            self.checks[event.round_number] = {
                "round_number": event.round_number, "questions": event.questions,
                "answers": event.answers, "correct": event.correct, "passed": event.passed,
            }
        elif isinstance(event, RoundEvent):
            self._on_round(event)
        elif isinstance(event, GameEndEvent):
            self._on_end(event)

    @staticmethod
    def _write(f, record: dict) -> None:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
        f.flush()

    def _on_call(self, e: CallEvent) -> None:
        if e.model_id:
            self.model_ids.add(e.model_id)
        usage = e.usage or {}
        for ours, theirs in (("prompt", "prompt_tokens"), ("completion", "completion_tokens"),
                             ("total", "total_tokens")):
            self.tokens[ours] += usage.get(theirs) or 0
        record = {
            **self.game,
            "kind": e.kind, "round_number": e.round_number, "attempt": e.attempt, "seed": e.seed,
            "timestamp": self.clock(), "model_id": e.model_id, "provider": e.provider, "messages": e.messages,
            "request_params": {k: v for k, v in e.request.items() if k != "messages"},
            "raw_text": e.raw_text, "thinking_text": e.thinking, "finish_reason": e.finish_reason,
            "usage": e.usage, "transport_attempts": e.transport_attempts, "latency_s": e.latency_s,
            "parse_ok": e.parse_ok, "parse_error": e.parse_error,
        }
        self._write(self._calls_f, _checked(record, CALL_FIELDS))

    def _on_round(self, e: RoundEvent) -> None:
        check = self.checks.get(e.round_number)
        record = {
            **self.game,
            "round_number": e.round_number, "game_phase": e.game_phase,
            "opponent_strategy": e.opponent_strategy, "opponent_move": e.opponent_move,
            "subject_move": e.subject_move, "subject_payoff": e.subject_payoff,
            "opponent_payoff": e.opponent_payoff,
            "subject_cumulative_score": e.subject_cumulative_score,
            "opponent_cumulative_score": e.opponent_cumulative_score,
            "subject_reasoning_text": e.subject_reasoning, "subject_thinking_text": e.subject_thinking,
            "attempts": e.attempts, "parse_retry_needed": e.attempts > 1,
            "comprehension_check_passed": check["passed"] if check else None,
            "timestamp": self.clock(),
        }
        self._write(self._rounds_f, _checked(record, ROUND_FIELDS))
        self.rounds.append(record)

    def _on_end(self, e: GameEndEvent) -> None:
        self._rounds_f.close()
        self._calls_f.close()
        summary = {
            "schema_version": SCHEMA_VERSION, **self.game, "spec": self.spec,
            "status": e.status, "abort_reason": e.abort_reason, "abort_detail": e.abort_detail,
            "aborted_round": e.aborted_round, "rounds_played": e.rounds_played,
            "subject_score": e.subject_score, "opponent_score": e.opponent_score,
            "invalid_replies": e.invalid_replies, "checks_passed": e.checks_passed,
            "checks_total": e.checks_total,
            "comprehension": [self.checks[t] for t in sorted(self.checks)],
            "model_ids_seen": sorted(self.model_ids), "tokens": self.tokens,
            "code_version": self.code_version, "started_at": self.started_at,
            "finished_at": self.clock(),
        }
        _checked(summary, SUMMARY_FIELDS)
        self.paths.transcript.write_text(
            render_transcript(self.game, self.rounds, self.checks, summary), encoding="utf-8")
        tmp = self.paths.summary.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, self.paths.summary)       # atomic: the summary appears all at once

    def close(self) -> None:
        """Close files without writing a summary (game crashed). Leaves it incomplete."""
        for f in (self._rounds_f, self._calls_f):
            if not f.closed:
                f.close()
