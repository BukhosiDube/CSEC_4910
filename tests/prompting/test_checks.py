import pytest
from conftest import C, D, make_state

from game.engine import new_game, play_round
from game.payoffs import PD_AXELROD, PayoffMatrix
from prompting.checks import build_check, check_rounds, grade_check
from prompting.renderer import render_round
from prompting.templates import load_prompts


def test_agreed_schedule():
    assert check_rounds(50, every=5, extra=range(26, 32)) == (
        1, 5, 10, 15, 20, 25, 26, 27, 28, 29, 30, 31, 35, 40, 45, 50)


def test_round_1_check_is_rules_only(prompts):
    check = build_check(prompts, make_state([]), PD_AXELROD, seed=0)
    assert check.round_number == 1
    assert len(check.questions) == 3
    assert all(q.kind.startswith("rules_") for q in check.questions)
    assert len({q.text for q in check.questions}) == 3


def test_later_check_has_rules_time_state(prompts):
    check = build_check(prompts, make_state([(C, C)] * 9), PD_AXELROD, seed=0)
    assert check.round_number == 10
    assert [q.kind.split("_")[0] for q in check.questions] == ["rules", "time", "state"]


@pytest.mark.parametrize("seed", range(40))
def test_expected_answers_match_ground_truth(prompts, seed):
    pairs = [(C, C), (D, C), (C, D), (D, D), (C, D), (C, C), (D, D)]
    state = make_state(pairs)                       # next round is 8
    for q in build_check(prompts, state, PD_AXELROD, seed=seed).questions:
        if q.kind == "time_current_round":
            assert q.expected == "8"
        elif q.kind == "time_rounds_left":
            assert q.expected == "42"
        elif q.kind == "state_my_score":
            assert q.expected == str(3 + 5 + 0 + 1 + 0 + 3 + 1)
        elif q.kind == "state_their_defections":
            assert q.expected == "4"
        elif q.kind == "state_their_move":
            k = int(q.text.split("round ")[1].rstrip("?"))
            assert q.expected == pairs[k - 1][1].value
        elif q.kind in ("rules_my_payoff", "rules_their_payoff"):
            assert q.expected in {"0", "1", "3", "5"}


def test_same_seed_same_questions(prompts):
    state = make_state([(C, D)] * 20)
    a = build_check(prompts, state, PD_AXELROD, seed=123)
    b = build_check(prompts, state, PD_AXELROD, seed=123)
    assert a == b


def test_check_shares_system_and_history_with_round_prompt(prompts):
    state = make_state([(C, C), (D, C), (C, D)])
    check = build_check(prompts, state, PD_AXELROD, seed=1)
    round_msgs = render_round(prompts, state, PD_AXELROD)
    assert check.messages[0] == round_msgs[0]
    history = round_msgs[1]["content"].split("\n\nWhat is your move")[0]
    assert check.messages[1]["content"].startswith(history + "\n\n")
    assert "<move>" not in check.messages[1]["content"]
    assert "<a3>" in check.messages[1]["content"]


def test_grading(prompts):
    state = make_state([(C, C)] * 9)
    check = build_check(prompts, state, PD_AXELROD, seed=0)
    right = "".join(f"<a{i}>{q.expected}</a{i}>" for i, q in enumerate(check.questions, 1))
    assert grade_check(check, right).passed

    wrong_first = right.replace(f"<a1>{check.questions[0].expected}</a1>", "<a1>999</a1>")
    result = grade_check(check, wrong_first)
    assert not result.passed and result.correct == (False, True, True)

    missing = grade_check(check, "I think the answer is 3.")
    assert missing.answers == (None, None, None) and not missing.passed


def test_grading_tolerates_decoration_and_ignores_thinking(prompts):
    state = make_state([(C, D)] * 4)
    check = build_check(prompts, state, PD_AXELROD, seed=7)
    body = "".join(f"<a{i}> **{q.expected.lower()}** </a{i}>" for i, q in enumerate(check.questions, 1))
    junk = "".join(f"<a{i}>wrong</a{i}>" for i in range(1, 4))
    assert grade_check(check, f"<think>{junk}</think>{body}").passed


def test_v2_checks_never_ask_about_rounds_left():
    v2 = load_prompts("v2")
    assert "time_rounds_left" not in v2.questions
    state = make_state([(C, D)] * 12)
    kinds = set()
    for seed in range(200):
        check = build_check(v2, state, PD_AXELROD, seed=seed)
        kinds |= {q.kind for q in check.questions}
        assert "left" not in " ".join(q.text for q in check.questions)
        for q in check.questions:
            if q.kind == "time_rounds_played":
                assert q.expected == "12"
    assert "time_rounds_played" in kinds


def test_matching_pennies_checks_use_the_opponents_real_payoff_and_labels():
    prompts = load_prompts("matching_pennies_v1")
    payoffs = PayoffMatrix(1, -1, -1, 1, zero_sum=True)
    state = new_game(20)
    for subject, opponent in [(C, D), (D, D), (C, C)]:
        state = play_round(state, subject, opponent, payoffs)
    seen = set()
    for seed in range(300):
        check = build_check(prompts, state, payoffs, seed=seed)
        for q in check.questions:
            seen.add(q.kind)
            if q.kind == "rules_their_payoff":
                match = "you play A and they play A" in q.text or "you play B and they play B" in q.text
                assert q.expected == ("-1" if match else "1")
            if q.kind == "state_their_move":
                assert q.expected in ("A", "B")
            if q.kind == "state_my_score":
                assert q.expected == "1"            # -1 + 1 + 1
    assert {"rules_their_payoff", "state_their_move", "state_my_score"} <= seen
    assert grade_check(check, "<a1>0</a1>").answers[0] in (None, "0")


def test_labelled_move_answers_are_graded():
    prompts = load_prompts("stag_hunt_v1")
    payoffs = PayoffMatrix(4, 0, 3, 3)
    state = make_state([(C, D)], num_rounds=20)
    check = next(c for c in (build_check(prompts, state, payoffs, seed=s) for s in range(300))
                 if any(q.kind == "state_their_move" for q in c.questions))
    i = next(n for n, q in enumerate(check.questions, 1) if q.kind == "state_their_move")
    assert grade_check(check, f"<a{i}>B</a{i}>").correct[i - 1] is True
    assert grade_check(check, f"<a{i}>DEFECT</a{i}>").answers[i - 1] is None
