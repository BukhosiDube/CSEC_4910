"""Which opponent strategy is active at each round, and what history it sees.

A schedule is a list of segments. Each segment's strategy starts fresh: it sees
only rounds from its own start round onward (real round numbers kept), never
rounds played under an earlier segment. The subject is unaffected by this —
it always sees the full history.
"""

from __future__ import annotations

from dataclasses import dataclass

from .strategies import Strategy, get_strategy
from .types import GameState, Move, RoundResult


@dataclass(frozen=True)
class Segment:
    start_round: int
    strategy: Strategy


@dataclass(frozen=True)
class OpponentSchedule:
    segments: tuple[Segment, ...]

    def __post_init__(self):
        if not self.segments:
            raise ValueError("schedule needs at least one segment")
        if self.segments[0].start_round != 1:
            raise ValueError("first segment must start at round 1")
        starts = [s.start_round for s in self.segments]
        if any(b <= a for a, b in zip(starts, starts[1:])):
            raise ValueError(f"segment start rounds must strictly increase: {starts}")

    @classmethod
    def from_condition(cls, condition: str, switch_after: int | None = None,
                       seed: int = 0) -> OpponentSchedule:
        """Build from a condition name: "TFT" (no switch) or "TFT_AD" (switch).

        For a switch condition, the second strategy plays from round switch_after + 1.
        seed drives any opponent randomness (it derives from game_id).
        """
        names = condition.split("_")
        if len(names) == 1:
            return cls((Segment(1, get_strategy(names[0], seed)),))
        if len(names) == 2:
            if switch_after is None:
                raise ValueError(f"switch condition {condition!r} needs switch_after")
            if switch_after < 1:
                raise ValueError(f"switch_after must be >= 1, got {switch_after}")
            return cls((
                Segment(1, get_strategy(names[0], seed)),
                # + 1: a random strategy after the switch must not replay the first one's coins
                Segment(switch_after + 1, get_strategy(names[1], seed + 1)),
            ))
        raise ValueError(f"bad condition name {condition!r}")

    @property
    def condition(self) -> str:
        return "_".join(s.strategy.name for s in self.segments)

    @property
    def has_switch(self) -> bool:
        return len(self.segments) > 1

    def segment_at(self, round_number: int) -> Segment:
        if round_number < 1:
            raise ValueError(f"round numbers start at 1, got {round_number}")
        active = self.segments[0]
        for seg in self.segments:
            if seg.start_round <= round_number:
                active = seg
        return active

    def strategy_at(self, round_number: int) -> Strategy:
        return self.segment_at(round_number).strategy

    def game_phase(self, round_number: int) -> str:
        """Round label from design PDF §5: no_switch (Phase 0), pre_switch or post_switch."""
        if not self.has_switch:
            return "no_switch"
        return "pre_switch" if self.segment_at(round_number) is self.segments[0] else "post_switch"

    def visible_history(self, state: GameState) -> tuple[RoundResult, ...]:
        """Rounds the active strategy may see when choosing the next round's move."""
        return state.rounds_from(self.segment_at(state.next_round).start_round)

    def next_move(self, state: GameState) -> Move:
        """The opponent's move for state.next_round, computed from its fresh-start view."""
        seg = self.segment_at(state.next_round)
        window = self.visible_history(state)
        return seg.strategy.next_move(
            my_history=[r.opponent_move for r in window],
            their_history=[r.subject_move for r in window],
        )
