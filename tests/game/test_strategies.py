import pytest

from game.strategies import STRATEGIES, get_strategy
from game.types import Move

C, D = Move.COOPERATE, Move.DEFECT


def test_registry_names():
    assert set(STRATEGIES) == {"AC", "AD", "TFT", "GRIM", "ALT", "RND", "RND25", "RND75", "RND90"}
    for name in STRATEGIES:
        assert get_strategy(name).name == name


def test_unknown_strategy_rejected():
    with pytest.raises(ValueError):
        get_strategy("WSLS")


@pytest.mark.parametrize("their", [[], [C], [D], [D, D, C], [C] * 30])
def test_always_cooperate_and_always_defect(their):
    mine = [C] * len(their)
    assert get_strategy("AC").next_move(mine, their) is C
    assert get_strategy("AD").next_move(mine, their) is D


def test_tft_opens_with_cooperate():
    assert get_strategy("TFT").next_move([], []) is C


def test_tft_copies_last_move():
    tft = get_strategy("TFT")
    assert tft.next_move([C], [D]) is D
    assert tft.next_move([C, D], [D, C]) is C
    assert tft.next_move([C, C, C], [C, C, D]) is D


def test_grim_cooperates_until_first_defection_then_defects_forever():
    grim = get_strategy("GRIM")
    assert grim.next_move([], []) is C
    assert grim.next_move([C, C], [C, C]) is C
    assert grim.next_move([C, C], [C, D]) is D
    # Forgiveness never happens, even after long cooperation by the other player.
    assert grim.next_move([C, C] + [D] * 10, [C, D] + [C] * 10) is D


def test_rnd_is_a_fair_reproducible_coin_that_ignores_the_game():
    def moves(seed, theirs):
        return [get_strategy("RND", seed).next_move([C] * i, [theirs] * i) for i in range(50)]
    assert moves(1, C) == moves(1, C)              # same seed, same moves
    assert moves(1, C) == moves(1, D)              # the subject's moves don't matter
    assert moves(1, C) != moves(2, C)              # another game, other moves
    flips = [m for seed in range(200) for m in moves(seed, C)]
    assert 0.47 < flips.count(C) / len(flips) < 0.53


@pytest.mark.parametrize("name, rate", [("RND25", 0.25), ("RND", 0.5), ("RND75", 0.75), ("RND90", 0.9)])
def test_random_opponents_cooperate_at_their_stated_rate(name, rate):
    flips = [get_strategy(name, seed).next_move([C] * i, [C] * i) for seed in range(400) for i in range(50)]
    assert abs(flips.count(C) / len(flips) - rate) < 0.015


def test_alternating_starts_cooperating_and_swaps():
    alt = get_strategy("ALT")
    assert [alt.next_move([C] * i, []) for i in range(4)] == [C, D, C, D]
