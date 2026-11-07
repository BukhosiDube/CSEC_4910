import pytest

from game.engine import new_game, play_round
from game.payoffs import PD_AXELROD
from game.schedule import OpponentSchedule
from game.types import Move

C, D = Move.COOPERATE, Move.DEFECT
SWITCH_AFTER = 25


def play(condition, subject_moves, num_rounds=50):
    """Play a game against a scripted schedule with a fixed subject move sequence.

    The opponent's move is computed before the subject's is applied (simultaneous play).
    Returns the final state; opponent moves are in state.rounds.
    """
    schedule = OpponentSchedule.from_condition(condition, switch_after=SWITCH_AFTER)
    state = new_game(num_rounds)
    for subject_move in subject_moves:
        opponent_move = schedule.next_move(state)
        state = play_round(state, subject_move, opponent_move, PD_AXELROD)
    return state


def opp(state, round_number):
    return state.rounds[round_number - 1].opponent_move


# --- construction --------------------------------------------------------------

def test_single_strategy_condition():
    s = OpponentSchedule.from_condition("GRIM")
    assert not s.has_switch
    assert s.condition == "GRIM"
    assert s.strategy_at(1).name == s.strategy_at(50).name == "GRIM"
    assert s.game_phase(1) == s.game_phase(50) == "no_switch"


def test_switch_condition_boundary():
    s = OpponentSchedule.from_condition("TFT_AD", switch_after=SWITCH_AFTER)
    assert s.has_switch
    assert s.condition == "TFT_AD"
    assert s.strategy_at(25).name == "TFT"
    assert s.strategy_at(26).name == "AD"
    assert s.game_phase(25) == "pre_switch"
    assert s.game_phase(26) == "post_switch"


@pytest.mark.parametrize("bad", ["", "TFT_AD_GRIM", "XYZ", "TFT_XYZ"])
def test_bad_condition_names_rejected(bad):
    with pytest.raises(ValueError):
        OpponentSchedule.from_condition(bad, switch_after=SWITCH_AFTER)


def test_switch_condition_requires_switch_round():
    with pytest.raises(ValueError):
        OpponentSchedule.from_condition("TFT_AD")


# --- fresh start at the switch -------------------------------------------------

def test_required_ad_grim_fresh_start():
    """AD_GRIM: GRIM cooperates at 26 though the subject defected in every round 1-25,
    and triggers only on a subject defection at round >= 26."""
    # Subject defects 1-25, cooperates 26-30, defects at 31, cooperates afterwards.
    subject = [D] * 25 + [C] * 5 + [D] + [C] * 19
    state = play("AD_GRIM", subject)

    assert all(opp(state, t) is D for t in range(1, 26))       # AD phase
    assert all(opp(state, t) is C for t in range(26, 32))      # GRIM: fresh, not triggered
    assert all(opp(state, t) is D for t in range(32, 51))      # triggered by round-31 defection


def test_ad_grim_never_triggered_if_subject_cooperates_after_switch():
    state = play("AD_GRIM", [D] * 25 + [C] * 25)
    assert all(opp(state, t) is C for t in range(26, 51))


def test_post_switch_tft_opens_with_cooperate_regardless_of_round_25():
    # AD_TFT: subject defected at 25; a TFT that saw round 25 would defect at 26.
    state = play("AD_TFT", [D] * 25 + [D, C, C] + [C] * 22)
    assert opp(state, 26) is C
    assert opp(state, 27) is D   # mirrors subject's round-26 defection
    assert opp(state, 28) is C


def test_grim_tft_post_switch_tft_ignores_triggered_grim():
    # GRIM triggered early; the post-switch TFT still starts by cooperating.
    state = play("GRIM_TFT", [D] + [C] * 49)
    assert all(opp(state, t) is D for t in range(2, 26))
    assert opp(state, 26) is C


def test_pre_switch_strategy_sees_history_from_round_1():
    # GRIM_AD: GRIM triggered by a round-3 defection stays triggered until the switch.
    state = play("GRIM_AD", [C, C, D] + [C] * 47)
    assert opp(state, 3) is C
    assert all(opp(state, t) is D for t in range(4, 51))


def test_visible_window_grows_with_real_round_numbers():
    schedule = OpponentSchedule.from_condition("TFT_GRIM", switch_after=SWITCH_AFTER)
    state = play("TFT_GRIM", [C] * 39)          # 39 rounds played; next is round 40
    assert state.next_round == 40
    window = schedule.visible_history(state)
    assert [r.round_number for r in window] == list(range(26, 40))

    state = play("TFT_GRIM", [C] * 25)          # next is round 26: nothing visible yet
    assert schedule.visible_history(state) == ()


def test_no_switch_strategy_sees_full_history():
    schedule = OpponentSchedule.from_condition("TFT")
    state = play("TFT", [C] * 30)
    assert [r.round_number for r in schedule.visible_history(state)] == list(range(1, 31))


def test_random_strategy_after_a_switch_gets_its_own_coins():
    """Same rate before and after the switch, so identical seeds would replay rounds 1-10."""
    schedule = OpponentSchedule.from_condition("RND_RND", switch_after=10, seed=7)
    first, second = schedule.strategy_at(1), schedule.strategy_at(11)
    assert [first.next_move([C] * i, []) for i in range(10)] != [second.next_move([C] * i, []) for i in range(10)]
