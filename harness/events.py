"""Events emitted by the runner. Storage (step 5) turns these into log files;
until then, tests collect them in a list. Events hold plain data only."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Union


@dataclass(frozen=True)
class CallEvent:
    """Every request sent to a model, including failed parses and check calls."""
    kind: str                      # "move" or "comprehension"
    round_number: int
    attempt: int                   # 1 = first try; 2+ = identical re-asks
    seed: int | None
    messages: list[dict[str, str]]
    raw_text: str
    thinking: str | None
    model_id: str | None
    provider: str | None
    finish_reason: str | None
    usage: dict[str, Any] | None
    request: dict[str, Any]
    transport_attempts: int        # network-level tries inside the backend
    latency_s: float
    parse_ok: bool | None          # None for comprehension calls
    parse_error: str | None = None


@dataclass(frozen=True)
class CheckEvent:
    round_number: int              # the round this check came before
    questions: list[dict[str, str]]  # kind, text, answer_type, expected
    answers: list[str | None]
    correct: list[bool]
    passed: bool


@dataclass(frozen=True)
class RoundEvent:
    round_number: int
    game_phase: str                # "no_switch" | "pre_switch" | "post_switch"
    opponent_strategy: str
    subject_move: str
    opponent_move: str
    subject_payoff: int
    opponent_payoff: int
    subject_cumulative_score: int
    opponent_cumulative_score: int
    subject_reasoning: str | None  # <reasoning> block
    subject_thinking: str | None   # hidden thinking from the server
    attempts: int                  # move requests needed this round (1 = no re-ask)


@dataclass(frozen=True)
class GameEndEvent:
    status: str                    # "completed" | "aborted"
    abort_reason: str | None       # "invalid_output" | None
    abort_detail: str | None
    aborted_round: int | None
    rounds_played: int
    subject_score: int
    opponent_score: int
    checks_passed: int
    checks_total: int
    invalid_replies: int           # move attempts that could not be parsed


Event = Union[CallEvent, CheckEvent, RoundEvent, GameEndEvent]


# --- three-player games (game.group): the same records, tagged with the seat they belong to ---------

@dataclass(frozen=True)
class GroupCallEvent(CallEvent):
    seat: int = 0                  # 0-based; shown to the models as Player seat + 1


@dataclass(frozen=True)
class GroupCheckEvent(CheckEvent):
    seat: int = 0


@dataclass(frozen=True)
class GroupRoundEvent:
    round_number: int
    game_phase: str                # "no_switch" | "pre_switch" | "post_switch" (from the scripted seat, if any)
    players: list[str]             # by seat: model key, or "scripted:<condition>"
    strategies: list[str | None]   # by seat: active scripted strategy this round, None for LLM seats
    moves: list[str]
    payoffs: list[float]
    cumulative_scores: list[float]
    reasoning: list[str | None]    # <reasoning> block by seat (None for scripted seats)
    thinking: list[str | None]
    attempts: list[int]            # move requests by seat (0 for scripted seats)


@dataclass(frozen=True)
class GroupEndEvent:
    status: str                    # "completed" | "aborted"
    abort_reason: str | None
    abort_detail: str | None
    aborted_round: int | None
    aborted_seat: int | None
    rounds_played: int
    players: list[str]
    scores: list[float]
    checks_passed: list[int]       # by seat (0 for scripted seats)
    checks_total: list[int]
    invalid_replies: list[int]
