import dataclasses

import pytest

from game.engine import GameOverError, new_game, play_round
from game.payoffs import PD_AXELROD
from game.types import Move

C, D = Move.COOPERATE, Move.DEFECT


def test_new_game_is_empty():
    state = new_game(50)
    assert state.rounds == ()
    assert state.next_round == 1
    assert not state.is_over
    assert state.subject_score == state.opponent_score == 0


def test_play_round_records_and_scores():
    state = play_round(new_game(50), D, C, PD_AXELROD)
    (r,) = state.rounds
    assert (r.round_number, r.subject_move, r.opponent_move) == (1, D, C)
    assert (r.subject_payoff, r.opponent_payoff) == (5, 0)
    assert state.next_round == 2


def test_play_round_does_not_mutate_input():
    s0 = new_game(50)
    s1 = play_round(s0, C, C, PD_AXELROD)
    assert s0.rounds == ()
    assert len(s1.rounds) == 1
    with pytest.raises(dataclasses.FrozenInstanceError):
        s1.num_rounds = 10


def test_cumulative_scores():
    state = new_game(50)
    for subject, opponent in [(C, C), (C, D), (D, C), (D, D)]:
        state = play_round(state, subject, opponent, PD_AXELROD)
    assert state.subject_score == 3 + 0 + 5 + 1
    assert state.opponent_score == 3 + 5 + 0 + 1


def test_full_game_ends_and_rejects_extra_rounds():
    state = new_game(50)
    for _ in range(50):
        state = play_round(state, D, C, PD_AXELROD)
    assert state.is_over
    assert [r.round_number for r in state.rounds] == list(range(1, 51))
    assert (state.subject_score, state.opponent_score) == (250, 0)
    with pytest.raises(GameOverError):
        play_round(state, C, C, PD_AXELROD)


def test_rounds_from_keeps_real_numbers():
    state = new_game(50)
    for _ in range(30):
        state = play_round(state, C, C, PD_AXELROD)
    assert [r.round_number for r in state.rounds_from(26)] == [26, 27, 28, 29, 30]
