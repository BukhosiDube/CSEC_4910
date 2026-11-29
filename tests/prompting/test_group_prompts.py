"""Three-player prompts: each seat's view, the payoff list, no leaks, and checks graded from the true state."""

import pytest

from game.group import C, D, GROUP_PD_3, new_group_game, play_group_round
from prompting.group import (build_group_check, grade_group_check, load_group_prompts, render_group_round,
                             system_message)
from prompting.parser import parse_reply

P = load_group_prompts("group_pd_v1")


def state_after(*rounds):
    s = new_group_game(3, 50)
    for moves in rounds:
        s = play_group_round(s, moves, GROUP_PD_3)
    return s


def test_system_message_lists_every_payoff_and_hides_the_length():
    text = system_message(P, 1, 3, GROUP_PD_3)
    assert "You are Player 2. The other players are Player 1 and Player 3." in text
    for line in ("both others COOPERATE: you get 3.", "exactly one other player COOPERATES: you get 1.5.",
                 "neither other player COOPERATES: you get 0.", "You DEFECT and both others COOPERATE: you get 5.",
                 "You DEFECT and exactly one other player COOPERATES: you get 3.",
                 "You DEFECT and neither other player COOPERATES: you get 1."):
        assert line in text
    assert "50" not in text
    for leak in ("AI", "model", "scripted", "strategy", "message", "collu", "price"):
        assert leak.lower() not in text.lower(), leak


def test_each_seat_sees_the_same_round_from_its_own_side():
    s = state_after((C, D, C))
    seat0 = render_group_round(P, s, GROUP_PD_3, 0)[1]["content"]
    seat1 = render_group_round(P, s, GROUP_PD_3, 1)[1]["content"]
    assert seat0.startswith("Round 2.\nHistory so far:\n")
    assert ("Round 1: You played COOPERATE, Player 2 played DEFECT, Player 3 played COOPERATE. Your payoff: 1.5. "
            "Player 2's payoff: 5. Player 3's payoff: 1.5.") in seat0
    assert ("Round 1: You played DEFECT, Player 1 played COOPERATE, Player 3 played COOPERATE. Your payoff: 5. "
            "Player 1's payoff: 1.5. Player 3's payoff: 1.5.") in seat1
    assert "None yet. This is the first round." in render_group_round(P, state_after(), GROUP_PD_3, 2)[1]["content"]


def test_move_replies_parse_with_the_two_player_parser():
    assert parse_reply("<reasoning>keep it high</reasoning>\n<move>COOPERATE</move>").move is C


def test_first_check_asks_three_payoff_questions_with_halves():
    chk = build_group_check(P, state_after(), GROUP_PD_3, seat=0, seed=3)
    assert len(chk.questions) == 3 and all(q.kind.startswith("rules_") for q in chk.questions)
    assert all(float(q.expected) in (0, 1, 1.5, 3, 5) for q in chk.questions)


@pytest.mark.parametrize("seed", range(40))
def test_later_checks_are_graded_from_the_true_state(seed):
    s = state_after((C, D, C), (D, D, C), (C, C, C))
    chk = build_group_check(P, s, GROUP_PD_3, seat=2, seed=seed)
    assert [q.kind.split("_")[0] for q in chk.questions] == ["rules", "time", "state"]
    right = "".join(f"<a{i}>{q.expected}</a{i}>" for i, q in enumerate(chk.questions, 1))
    assert grade_group_check(chk, right).passed
    q = {x.kind: x for x in chk.questions}
    if "state_my_score" in q:
        assert q["state_my_score"].expected == "4.5"          # seat 3: 1.5 + 0 + 3
    if "state_player_defections" in q:
        assert q["state_player_defections"].expected in ("1", "2")


def test_number_answers_compare_as_numbers():
    chk = build_group_check(P, state_after((C, C, D)), GROUP_PD_3, seat=0, seed=1)
    nums = [i for i, q in enumerate(chk.questions, 1) if q.answer_type == "number"]
    reply = "".join(f"<a{i}>{q.expected + ('.0' if '.' not in q.expected else '0')}</a{i}>"
                    if i in nums else f"<a{i}>{q.expected}</a{i}>" for i, q in enumerate(chk.questions, 1))
    assert grade_group_check(chk, reply).passed                # "3.0" == 3, "1.50" == 1.5
    assert not grade_group_check(chk, "<a1>9/2</a1>").correct[0]
