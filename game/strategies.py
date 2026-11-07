"""Scripted opponent strategies.

Strategies hold no state between calls: each decision is a function of the
histories passed in. That is what makes the fresh start at the switch work —
the schedule controls which history a strategy sees.
"""

from __future__ import annotations

import random
from abc import ABC, abstractmethod
from collections.abc import Sequence

from .types import Move


class Strategy(ABC):
    name: str

    def __init__(self, seed: int = 0):
        self.seed = seed   # only strategies with randomness use it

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


class Alternating(Strategy):
    """Cooperate on the first round it plays, then swap every round."""

    name = "ALT"

    def next_move(self, my_history, their_history):
        return Move.COOPERATE if len(my_history) % 2 == 0 else Move.DEFECT


class RandomMove(Strategy):
    """Cooperate with a fixed probability, ignoring what anyone played.

    Each round's coin comes from the seed and the round's position, so there is still
    no state between calls and the same seed always gives the same moves.
    """

    name = "RND"
    cooperate_rate = 0.5

    def next_move(self, my_history, their_history):
        coin = random.Random(f"{self.seed}:{len(my_history)}").random()
        return Move.COOPERATE if coin < self.cooperate_rate else Move.DEFECT


class RandomMove25(RandomMove):
    name = "RND25"
    cooperate_rate = 0.25


class RandomMove75(RandomMove):
    name = "RND75"
    cooperate_rate = 0.75


class RandomMove90(RandomMove):
    name = "RND90"
    cooperate_rate = 0.90


STRATEGIES: dict[str, type[Strategy]] = {
    cls.name: cls for cls in (AlwaysCooperate, AlwaysDefect, TitForTat, GrimTrigger, Alternating,
                              RandomMove, RandomMove25, RandomMove75, RandomMove90)
}


def get_strategy(name: str, seed: int = 0) -> Strategy:
    try:
        return STRATEGIES[name](seed)
    except KeyError:
        raise ValueError(f"unknown strategy {name!r}; known: {sorted(STRATEGIES)}") from None
