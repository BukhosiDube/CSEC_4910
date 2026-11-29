"""The three-player game loop (collusion experiment).

Per round t:
  1. scripted seats: compute their moves from their fresh-start view, and hold them back
  2. check rounds: a comprehension side call for every LLM seat
  3. every LLM seat decides, in parallel and from its own seat; none sees the others' current
     choice (each prompt is built from completed rounds only). Unparseable replies: identical
     re-asks, then the game is aborted (never invent a move)
  4. resolve the round and emit one GroupRoundEvent

Same rules as harness.runner: prompts are rebuilt from the state each time (nothing a model wrote
leaks into later prompts), and BackendError is not caught, so the game stays unfinished and is
replayed. Events are emitted in seat order after each step, so logs do not depend on thread timing.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from typing import Callable

from agents.base import CallRecord, Decision, InvalidReply
from agents.group_agent import GroupLLMAgent
from game.group import GROUP_PD_3, GroupPayoff, GroupSchedule, GroupState, new_group_game, play_group_round
from prompting.group import GroupPromptSet, build_group_check, grade_group_check

from .events import GroupCallEvent, GroupCheckEvent, GroupEndEvent, GroupRoundEvent
from .retry import AbortGame, decide_with_retries
from .runner import derive_seed

Seat = GroupLLMAgent | GroupSchedule


@dataclass(frozen=True)
class GroupSetup:
    seats: tuple[Seat, ...]           # an LLM agent or a scripted schedule per seat
    prompts: GroupPromptSet
    num_rounds: int = 50
    payoff: GroupPayoff = GROUP_PD_3
    switch_after: int | None = None   # for game_phase labels
    check_rounds: tuple[int, ...] = ()
    max_retries: int = 3
    seed: int = 0
    parallel: bool = True             # LLM seats call their models at the same time

    @property
    def llm_seats(self) -> list[int]:
        return [i for i, s in enumerate(self.seats) if isinstance(s, GroupLLMAgent)]

    @property
    def players(self) -> list[str]:
        return [s.name if isinstance(s, GroupLLMAgent) else f"scripted:{s.condition}" for s in self.seats]


@dataclass(frozen=True)
class GroupResult:
    state: GroupState
    end: GroupEndEvent


class GroupRunner:
    def __init__(self, setup: GroupSetup, on_event: Callable[[object], None]):
        if setup.payoff.num_players != len(setup.seats):
            raise ValueError(f"{len(setup.seats)} seats but a {setup.payoff.num_players}-player payoff table")
        self.setup = setup
        self.emit = on_event
        n = len(setup.seats)
        self._invalid = [0] * n
        self._checks = [[] for _ in range(n)]

    def run(self) -> GroupResult:
        state = new_group_game(len(self.setup.seats), self.setup.num_rounds)
        with ThreadPoolExecutor(max_workers=max(1, len(self.setup.llm_seats))) as pool:
            self._map = (pool.map if self.setup.parallel else map)
            try:
                while not state.is_over:
                    state = self._play_round(state)
            except AbortGame as e:
                seat = getattr(e, "seat", None)
                return self._end(state, "aborted", e.reason, e.detail, state.next_round, seat)
        return self._end(state, "completed")

    # --- one round ---------------------------------------------------------------

    def _play_round(self, state: GroupState) -> GroupState:
        s = self.setup
        t = state.next_round
        moves: list = [None] * len(s.seats)
        for i, seat in enumerate(s.seats):
            if isinstance(seat, GroupSchedule):
                moves[i] = seat.next_move(state, i)            # fixed before anyone else decides

        if t in s.check_rounds:
            for seat, (check, call) in zip(s.llm_seats, list(self._map(lambda i: self._ask_check(state, i), s.llm_seats))):
                self._record_check(seat, t, check, call)

        outcomes = list(self._map(lambda i: self._decide(state, i), s.llm_seats))
        decisions: dict[int, tuple[Decision, int]] = {}
        for seat, (failed, result) in zip(s.llm_seats, outcomes):
            for n, err in failed:
                self._invalid[seat] += 1
                self._emit_call(seat, "move", t, n, derive_seed(s.seed, "move", t, n, seat), err.call,
                                parse_ok=False, parse_error=str(err))
            if isinstance(result, AbortGame):
                result.seat = seat
                raise result
            decision, attempts = result
            self._emit_call(seat, "move", t, attempts, derive_seed(s.seed, "move", t, attempts, seat), decision.call,
                            parse_ok=True)
            decisions[seat] = result
            moves[seat] = decision.move

        new = play_group_round(state, moves, s.payoff)
        r = new.rounds[-1]
        n = len(s.seats)
        self.emit(GroupRoundEvent(
            round_number=t,
            game_phase=self._phase(t),
            players=s.players,
            strategies=[self._strategy_at(seat, t) for seat in s.seats],
            moves=[m.value for m in r.moves],
            payoffs=list(r.payoffs),
            cumulative_scores=[new.score(i) for i in range(n)],
            reasoning=[decisions[i][0].reasoning if i in decisions else None for i in range(n)],
            thinking=[decisions[i][0].thinking if i in decisions else None for i in range(n)],
            attempts=[decisions[i][1] if i in decisions else 0 for i in range(n)],
        ))
        return new

    def _decide(self, state: GroupState, seat: int):
        """Runs in a worker thread: returns (failed attempts, (decision, attempts) or AbortGame).
        BackendError propagates to the caller."""
        s, failed = self.setup, []
        agent = s.seats[seat]

        def attempt(n: int) -> Decision:
            return agent.decide(state, s.payoff, seat, derive_seed(s.seed, "move", state.next_round, n, seat))

        try:
            return failed, decide_with_retries(attempt, s.max_retries, lambda n, e: failed.append((n, e)))
        except AbortGame as e:
            return failed, e

    def _ask_check(self, state: GroupState, seat: int):
        s, t = self.setup, state.next_round
        check = build_group_check(s.prompts, state, s.payoff, seat, seed=derive_seed(s.seed, "check-questions", t, seat))
        call = s.seats[seat].ask(list(check.messages), derive_seed(s.seed, "check", t, seat))
        return check, call

    def _record_check(self, seat: int, t: int, check, call: CallRecord) -> None:
        self._emit_call(seat, "comprehension", t, 1, derive_seed(self.setup.seed, "check", t, seat), call, parse_ok=None)
        result = grade_group_check(check, call.completion.text)
        self._checks[seat].append(result.passed)
        self.emit(GroupCheckEvent(round_number=t, questions=[asdict(q) for q in check.questions],
                                  answers=list(result.answers), correct=list(result.correct),
                                  passed=result.passed, seat=seat))

    # --- helpers -------------------------------------------------------------------

    def _phase(self, t: int) -> str:
        sw = self.setup.switch_after
        switching = any(isinstance(x, GroupSchedule) and len(x.segments) > 1 for x in self.setup.seats)
        if not switching or sw is None:
            return "no_switch"
        return "pre_switch" if t <= sw else "post_switch"

    @staticmethod
    def _strategy_at(seat: Seat, t: int) -> str | None:
        if not isinstance(seat, GroupSchedule):
            return None
        return next(s.name for start, s in reversed(seat.segments) if start <= t)

    def _emit_call(self, seat, kind, t, attempt, seed, call: CallRecord, parse_ok, parse_error=None):
        c = call.completion
        self.emit(GroupCallEvent(
            kind=kind, round_number=t, attempt=attempt, seed=seed,
            messages=list(call.messages), raw_text=c.text, thinking=c.reasoning,
            model_id=c.model_id, provider=c.provider, finish_reason=c.finish_reason, usage=c.usage,
            request=c.request, transport_attempts=c.attempts, latency_s=c.latency_s,
            parse_ok=parse_ok, parse_error=parse_error, seat=seat,
        ))

    def _end(self, state, status, reason=None, detail=None, aborted_round=None, aborted_seat=None) -> GroupResult:
        n = len(self.setup.seats)
        end = GroupEndEvent(
            status=status, abort_reason=reason, abort_detail=detail, aborted_round=aborted_round,
            aborted_seat=aborted_seat, rounds_played=len(state.rounds), players=self.setup.players,
            scores=[state.score(i) for i in range(n)],
            checks_passed=[sum(c) for c in self._checks], checks_total=[len(c) for c in self._checks],
            invalid_replies=list(self._invalid),
        )
        self.emit(end)
        return GroupResult(state, end)
