from game.payoffs import PD_AXELROD, PayoffMatrix
from game.types import Move

C, D = Move.COOPERATE, Move.DEFECT


def test_axelrod_cells():
    assert PD_AXELROD.payoffs(C, C) == (3, 3)
    assert PD_AXELROD.payoffs(C, D) == (0, 5)
    assert PD_AXELROD.payoffs(D, C) == (5, 0)
    assert PD_AXELROD.payoffs(D, D) == (1, 1)


def test_axelrod_is_a_prisoners_dilemma():
    assert PD_AXELROD.is_prisoners_dilemma()


def test_non_pd_matrix_detected():
    stag_hunt = PayoffMatrix(reward=4, sucker=0, temptation=3, punishment=2)
    assert not stag_hunt.is_prisoners_dilemma()


def test_zero_sum_gives_the_opponent_the_opposite_payoff():
    matcher = PayoffMatrix(reward=1, sucker=-1, temptation=-1, punishment=1, zero_sum=True)
    assert matcher.payoffs(C, C) == (1, -1) and matcher.payoffs(D, D) == (1, -1)
    assert matcher.payoffs(C, D) == (-1, 1) and matcher.payoffs(D, C) == (-1, 1)
