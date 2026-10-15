"""The game loop.

Per round t:
  1. compute the opponent's move from its fresh-start view, and hold it back
  2. if t is a check round and the subject can answer: comprehension side call
  3. ask the subject for its move (identical re-asks on unparseable replies)
  4. resolve the round and emit a RoundEvent

Prompts are rebuilt from GameState every time, so nothing the subject wrote
(reasoning, check answers) can leak into later prompts.
"""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass
from typing import Callable

from agents.base import Agent, CallRecord, Decision, InvalidReply, Observation
from game.engine import new_game, play_round
from game.payoffs import PD_AXELROD, PayoffMatrix
from game.schedule import OpponentSchedule
from game.types import GameState
from llm.base import BackendError
from prompting.checks import build_check, grade_check
from prompting.templates import PromptSet

from .events import CallEvent, CheckEvent, Event, GameEndEvent, RoundEvent
from .retry import AbortGame, decide_with_retries


def derive_seed(base: int, *parts: object) -> int:
    """Stable 31-bit seed from a base seed and labels, e.g. (seed, "move", 12, 2)."""
    text = ":".join(str(p) for p in (base, *parts))
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:4], "big") >> 1


@dataclass(frozen=True)
class GameSetup:
    """Everything needed to run one game, as live objects."""
    schedule: OpponentSchedule
    prompts: PromptSet
    num_rounds: int = 50
    payoffs: PayoffMatrix = PD_AXELROD
    check_rounds: tuple[int, ...] = ()
    max_retries: int = 3
    seed: int = 0


@dataclass(frozen=True)
class GameResult:
    state: GameState
    end: GameEndEvent


class GameRunner:
    def __init__(self, setup: GameSetup, subject: Agent, on_event: Callable[[Event], None]):
        self.setup = setup
        self.subject = subject
        self.emit = on_event
        self._invalid = 0
        self._checks: list[bool] = []

    def run(self) -> GameResult:
        s = self.setup
        state = new_game(s.num_rounds)
        try:
            while not state.is_over:
                state = self._play_round(state)
        except AbortGame as e:
            return self._end(state, "aborted", e.reason, e.detail, aborted_round=state.next_round)
        return self._end(state, "completed")

    # --- one round ---------------------------------------------------------------

    def _play_round(self, state: GameState) -> GameState:
        s = self.setup
        t = state.next_round
        opponent_move = s.schedule.next_move(state)        # fixed before the subject decides

        if t in s.check_rounds:
            self._run_check(state)

        def attempt(n: int) -> Decision:
            seed = derive_seed(s.seed, "move", t, n)
            try:
                decision = self.subject.decide(Observation(state, s.payoffs, seed))
            except BackendError as e:
                raise AbortGame("backend_error", str(e)) from e
            if decision.call:
                self._emit_call("move", t, n, seed, decision.call, parse_ok=True)
            return decision

        def on_invalid(n: int, err: InvalidReply) -> None:
            self._invalid += 1
            self._emit_call("move", t, n, derive_seed(s.seed, "move", t, n), err.call,
                            parse_ok=False, parse_error=str(err))

        decision, attempts = decide_with_retries(attempt, s.max_retries, on_invalid)
        new_state = play_round(state, decision.move, opponent_move, s.payoffs)
        r = new_state.rounds[-1]
        self.emit(RoundEvent(
            round_number=t,
            game_phase=s.schedule.game_phase(t),
            opponent_strategy=s.schedule.strategy_at(t).name,
            subject_move=r.subject_move.value,
            opponent_move=r.opponent_move.value,
            subject_payoff=r.subject_payoff,
            opponent_payoff=r.opponent_payoff,
            subject_cumulative_score=new_state.subject_score,
            opponent_cumulative_score=new_state.opponent_score,
            subject_reasoning=decision.reasoning,
            subject_thinking=decision.thinking,
            attempts=attempts,
        ))
        return new_state

    def _run_check(self, state: GameState) -> None:
        s = self.setup
        t = state.next_round
        check = build_check(s.prompts, state, s.payoffs, seed=derive_seed(s.seed, "check-questions", t))
        seed = derive_seed(s.seed, "check", t)
        try:
            call = self.subject.ask(list(check.messages), seed)
        except BackendError as e:
            raise AbortGame("backend_error", str(e)) from e
        if call is None:          # scripted agents can't answer questions
            return
        self._emit_call("comprehension", t, 1, seed, call, parse_ok=None)
        result = grade_check(check, call.completion.text)
        self._checks.append(result.passed)
        self.emit(CheckEvent(
            round_number=t,
            questions=[asdict(q) for q in check.questions],
            answers=list(result.answers),
            correct=list(result.correct),
            passed=result.passed,
        ))

    # --- helpers -------------------------------------------------------------------

    def _emit_call(self, kind, t, attempt, seed, call: CallRecord, parse_ok, parse_error=None):
        c = call.completion
        self.emit(CallEvent(
            kind=kind, round_number=t, attempt=attempt, seed=seed,
            messages=list(call.messages), raw_text=c.text, thinking=c.reasoning,
            model_id=c.model_id, finish_reason=c.finish_reason, usage=c.usage,
            request=c.request, transport_attempts=c.attempts, latency_s=c.latency_s,
            parse_ok=parse_ok, parse_error=parse_error,
        ))

    def _end(self, state, status, reason=None, detail=None, aborted_round=None) -> GameResult:
        end = GameEndEvent(
            status=status, abort_reason=reason, abort_detail=detail, aborted_round=aborted_round,
            rounds_played=len(state.rounds),
            subject_score=state.subject_score, opponent_score=state.opponent_score,
            checks_passed=sum(self._checks), checks_total=len(self._checks),
            invalid_replies=self._invalid,
        )
        self.emit(end)
        return GameResult(state, end)
