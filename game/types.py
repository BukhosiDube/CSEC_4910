"""Core value types. All immutable: playing a round returns a new GameState."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class Move(str, Enum):
    COOPERATE = "COOPERATE"
    DEFECT = "DEFECT"


@dataclass(frozen=True)
class RoundResult:
    round_number: int  # real round number, 1-based; never renumbered
    subject_move: Move
    opponent_move: Move
    subject_payoff: int
    opponent_payoff: int


@dataclass(frozen=True)
class GameState:
    num_rounds: int
    rounds: tuple[RoundResult, ...] = ()

    @property
    def next_round(self) -> int:
        """The round about to be played (1-based)."""
        return len(self.rounds) + 1

    @property
    def is_over(self) -> bool:
        return len(self.rounds) >= self.num_rounds

    @property
    def subject_score(self) -> int:
        return sum(r.subject_payoff for r in self.rounds)

    @property
    def opponent_score(self) -> int:
        return sum(r.opponent_payoff for r in self.rounds)

    def rounds_from(self, start_round: int) -> tuple[RoundResult, ...]:
        """Rounds with round_number >= start_round, real numbers kept."""
        return tuple(r for r in self.rounds if r.round_number >= start_round)
