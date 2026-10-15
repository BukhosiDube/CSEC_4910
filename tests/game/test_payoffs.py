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
