"""Scripted opponent strategies.

Strategies hold no state between calls: each decision is a function of the
histories passed in. That is what makes the fresh start at the switch work —
the schedule controls which history a strategy sees.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

from .types import Move


class Strategy(ABC):
    name: str

    @abstractmethod
    def next_move(self, my_history: Sequence[Move], their_history: Sequence[Move]) -> Move:
        """Move for the next round, given both players' moves so far (oldest first)."""

    def __repr__(self) -> str:
        return f"{type(self).__name__}()"


class AlwaysCooperate(Strategy):
    name = "AC"

    def next_move(self, my_history, their_history):
        return Move.COOPERATE


class AlwaysDefect(Strategy):
    name = "AD"

    def next_move(self, my_history, their_history):
        return Move.DEFECT


class TitForTat(Strategy):
    """Cooperate first, then copy the other player's previous move."""

    name = "TFT"

    def next_move(self, my_history, their_history):
        if not their_history:
            return Move.COOPERATE
        return their_history[-1]


class GrimTrigger(Strategy):
    """Cooperate until the other player defects once, then defect forever."""

    name = "GRIM"

    def next_move(self, my_history, their_history):
        return Move.DEFECT if Move.DEFECT in their_history else Move.COOPERATE


STRATEGIES: dict[str, type[Strategy]] = {
    cls.name: cls for cls in (AlwaysCooperate, AlwaysDefect, TitForTat, GrimTrigger)
}


def get_strategy(name: str) -> Strategy:
    try:
        return STRATEGIES[name]()
    except KeyError:
        raise ValueError(f"unknown strategy {name!r}; known: {sorted(STRATEGIES)}") from None
