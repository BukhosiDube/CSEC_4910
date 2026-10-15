"""Resolve rounds. Both moves arrive together (simultaneous play); the caller
is responsible for fixing the opponent's move before the subject decides."""

from __future__ import annotations

from .payoffs import PayoffMatrix
from .types import GameState, Move, RoundResult


class GameOverError(ValueError):
    pass


def new_game(num_rounds: int) -> GameState:
    if num_rounds < 1:
        raise ValueError(f"num_rounds must be >= 1, got {num_rounds}")
    return GameState(num_rounds=num_rounds)


def play_round(state: GameState, subject_move: Move, opponent_move: Move,
               payoffs: PayoffMatrix) -> GameState:
    """Apply one round and return the new state. The input state is unchanged."""
    if state.is_over:
        raise GameOverError(f"game already finished after {state.num_rounds} rounds")
    subject_payoff, opponent_payoff = payoffs.payoffs(subject_move, opponent_move)
    result = RoundResult(
        round_number=state.next_round,
        subject_move=subject_move,
        opponent_move=opponent_move,
        subject_payoff=subject_payoff,
        opponent_payoff=opponent_payoff,
    )
    return GameState(num_rounds=state.num_rounds, rounds=state.rounds + (result,))
