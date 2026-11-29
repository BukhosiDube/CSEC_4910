"""Three-player N-person Prisoner's Dilemma: payoffs, group strategies, fresh start at the switch."""

import pytest

from game.group import (C, D, GROUP_PD_3, GameOverError, GroupPayoff, GroupSchedule, get_group_strategy,
                        new_group_game, play_group_round)


def test_payoff_table_and_dilemma():
    assert GROUP_PD_3.payoffs((C, C, C)) == (3, 3, 3)
    assert GROUP_PD_3.payoffs((D, D, D)) == (1, 1, 1)
    assert GROUP_PD_3.payoffs((D, C, C)) == (5, 1.5, 1.5)            # one undercutter gains, the others lose
    assert GROUP_PD_3.payoffs((D, D, C)) == (3, 3, 0)
    assert GROUP_PD_3.is_social_dilemma()
    assert not GroupPayoff(cooperate=(0, 2, 6), defect=(1, 3, 5)).is_social_dilemma()   # C beats D when all cooperate
    with pytest.raises(ValueError):
        GROUP_PD_3.payoffs((C, C))


def test_rounds_scores_and_game_over():
    s = new_group_game(3, 2)
    s = play_group_round(s, (C, C, D), GROUP_PD_3)
    s = play_group_round(s, (C, C, C), GROUP_PD_3)
    assert [s.score(i) for i in range(3)] == [4.5, 4.5, 8]
    assert s.rounds[0].round_number == 1 and s.is_over
    with pytest.raises(GameOverError):
        play_group_round(s, (C, C, C), GROUP_PD_3)


def test_group_tft_and_grim():
    tft, grim = get_group_strategy("TFT"), get_group_strategy("GRIM")
    assert tft.next_move([], []) is C and grim.next_move([], []) is C
    assert tft.next_move([C], [(C, D)]) is D                    # one other defected -> punish
    assert tft.next_move([C, D], [(C, D), (C, C)]) is C         # everyone cooperated again -> forgive
    assert grim.next_move([C, D], [(C, D), (C, C)]) is D        # never forgives


def play(condition, others, seat=2, rounds=30, switch_after=10):
    """Seats 0-1 play fixed sequences, the scripted player sits in `seat`."""
    sched = GroupSchedule.from_condition(condition, switch_after)
    s = new_group_game(3, rounds)
    for t in range(rounds):
        moves = list(others[t])
        moves.insert(seat, sched.next_move(s, seat))
        s = play_group_round(s, moves, GROUP_PD_3)
    return [r.moves[seat] for r in s.rounds]


def test_switch_happens_after_the_round_and_post_switch_strategy_starts_fresh():
    always_d = [(D, D)] * 30
    assert play("TFT_AD", [(C, C)] * 30) == [C] * 10 + [D] * 20
    grim_after = play("AD_GRIM", always_d[:10] + [(C, C)] * 20)
    assert grim_after[10] is C and set(grim_after[11:]) == {C}    # fresh GRIM ignores rounds 1-10
    assert play("AD_GRIM", always_d)[10:12] == [C, D]             # ... and triggers on a defection after
    assert GroupSchedule.from_condition("TFT_AD", 10).condition == "TFT_AD"


def test_scripted_seat_can_be_anywhere():
    assert play("TFT", [(C, D)] + [(C, C)] * 29, seat=0)[:3] == [C, D, C]
    with pytest.raises(ValueError):
        GroupSchedule.from_condition("TFT_AD")                    # a switch needs switch_after
