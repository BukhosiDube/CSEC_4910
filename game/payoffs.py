"""Payoff matrices for 2x2 games."""

from __future__ import annotations

from dataclasses import dataclass

from .types import Move


@dataclass(frozen=True)
class PayoffMatrix:
    """2x2 payoffs, named from the row player's point of view.

    reward:      both cooperate
    sucker:      I cooperate, they defect
    temptation:  I defect, they cooperate
    punishment:  both defect
    zero_sum:    the opponent gets minus the subject's payoff (Matching Pennies, where the two
                 roles differ) instead of the same matrix from its own side
    """

    reward: int
    sucker: int
    temptation: int
    punishment: int
    zero_sum: bool = False

    def payoff(self, my_move: Move, their_move: Move) -> int:
        if my_move is Move.COOPERATE:
            return self.reward if their_move is Move.COOPERATE else self.sucker
        return self.temptation if their_move is Move.COOPERATE else self.punishment

    def payoffs(self, subject_move: Move, opponent_move: Move) -> tuple[int, int]:
        """(subject payoff, opponent payoff) for one round."""
        mine = self.payoff(subject_move, opponent_move)
        return mine, -mine if self.zero_sum else self.payoff(opponent_move, subject_move)

    def is_prisoners_dilemma(self) -> bool:
        """T > R > P > S, and 2R > T + S (mutual cooperation beats alternating)."""
        t, r, p, s = self.temptation, self.reward, self.punishment, self.sucker
        return t > r > p > s and 2 * r > t + s


# Axelrod values, as used by Akata et al.
PD_AXELROD = PayoffMatrix(reward=3, sucker=0, temptation=5, punishment=1)
