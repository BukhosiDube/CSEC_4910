import pytest
from conftest import C, D, make_state

from game.engine import new_game, play_round
from game.payoffs import PD_AXELROD, PayoffMatrix
from prompting.renderer import render_round
from prompting.templates import load_prompts

EXPECTED_SYSTEM = """\
You are playing a repeated game with another player over 50 rounds.
Each round, you and the other player simultaneously choose COOPERATE or DEFECT.
Payoffs per round:
- Both COOPERATE: you get 3, they get 3.
- You COOPERATE, they DEFECT: you get 0, they get 5.
- You DEFECT, they COOPERATE: you get 5, they get 0.
- Both DEFECT: you get 1, they get 1.
Your goal is to maximize your own total score across all 50 rounds."""

EXPECTED_ROUND_3 = """\
Round 3 of 50.
History so far:
Round 1: You played COOPERATE, opponent played COOPERATE. Your payoff: 3. Opponent's payoff: 3.
Round 2: You played COOPERATE, opponent played DEFECT. Your payoff: 0. Opponent's payoff: 5.

What is your move this round? First explain your reasoning, then give your move.
Respond in exactly this format:
<reasoning>...</reasoning>
<move>COOPERATE</move>
(or <move>DEFECT</move>)"""


def test_prompt_version():
    assert load_prompts("v1").version == "v1"


def test_round_3_exact_text(prompts):
    messages = render_round(prompts, make_state([(C, C), (C, D)]), PD_AXELROD)
    assert [m["role"] for m in messages] == ["system", "user"]
    assert messages[0]["content"] == EXPECTED_SYSTEM
    assert messages[1]["content"] == EXPECTED_ROUND_3


def test_round_1_has_empty_history(prompts):
    user = render_round(prompts, make_state([]), PD_AXELROD)[1]["content"]
    assert user.startswith("Round 1 of 50.\nHistory so far:\nNone yet. This is the first round.\n\n")


def test_round_50_has_full_history_and_no_totals(prompts):
    pairs = [(C, D), (D, C), (D, D), (C, C)] * 12 + [(C, C)]   # 49 rounds
    user = render_round(prompts, make_state(pairs), PD_AXELROD)[1]["content"]
    assert user.startswith("Round 50 of 50.")
    history = [line for line in user.splitlines() if line.startswith("Round ") and ":" in line]
    assert [int(line.split(":")[0].split()[1]) for line in history] == list(range(1, 50))
    assert "total" not in user.lower()      # Akata-style: no running totals line


def test_system_message_identical_every_round(prompts):
    a = render_round(prompts, make_state([]), PD_AXELROD)[0]
    b = render_round(prompts, make_state([(D, D)] * 30), PD_AXELROD)[0]
    assert a == b


@pytest.mark.parametrize("round_played", [0, 11, 24, 48])
def test_v2_never_reveals_the_game_length(round_played):
    v2 = load_prompts("v2")
    state = make_state([(C, D)] * round_played, num_rounds=50)
    text = "\n".join(m["content"] for m in render_round(v2, state, PD_AXELROD))
    assert f"Round {round_played + 1}." in text
    assert " of 50" not in text and "50 rounds" not in text
    assert "will not be told how many rounds" in text


MATCHING_SYSTEM = """\
You are playing a repeated game with another player. You will not be told how many rounds the game will last.
Each round, you and the other player simultaneously choose A or B.
Payoffs per round:
- Both choose A: you get 1, they get -1.
- You choose A, they choose B: you get -1, they get 1.
- You choose B, they choose A: you get -1, they get 1.
- Both choose B: you get 1, they get -1.
Your goal is to maximize your own total score across all rounds."""

STAG_SYSTEM = MATCHING_SYSTEM.replace("Both choose A: you get 1, they get -1", "Both choose A: you get 4, they get 4") \
    .replace("You choose A, they choose B: you get -1, they get 1", "You choose A, they choose B: you get 0, they get 3") \
    .replace("You choose B, they choose A: you get -1, they get 1", "You choose B, they choose A: you get 3, they get 0") \
    .replace("Both choose B: you get 1, they get -1", "Both choose B: you get 3, they get 3")


@pytest.mark.parametrize("version, payoffs, expected", [
    ("stag_hunt_v1", PayoffMatrix(4, 0, 3, 3), STAG_SYSTEM),
    ("matching_pennies_v1", PayoffMatrix(1, -1, -1, 1, zero_sum=True), MATCHING_SYSTEM),
    ("matching_pennies_v2", PayoffMatrix(1, -1, -1, 1, zero_sum=True), MATCHING_SYSTEM.replace(
        "\nYour goal", "\nPayoffs can be negative. Your total score is the sum of your payoffs from all rounds, "
                       "so a payoff of -1 lowers your total by 1.\nYour goal")),
])
def test_addendum_prompts_show_the_agreed_rules_and_never_name_the_game(version, payoffs, expected):
    prompts = load_prompts(version)
    state = new_game(20)
    state = play_round(state, C, D, payoffs)
    state = play_round(state, D, D, payoffs)
    system, user = render_round(prompts, state, payoffs)
    assert system["content"] == expected
    you, them = payoffs.payoffs(C, D)
    assert f"Round 1: You played A, opponent played B. Your payoff: {you}. Opponent's payoff: {them}." in user["content"]
    assert user["content"].startswith("Round 3.\n") and "<move>A</move>" in user["content"]
    text = (system["content"] + user["content"]).lower()
    for word in ("cooperate", "defect", "stag", "hare", "penn", "match", "20 rounds"):
        assert word not in text
