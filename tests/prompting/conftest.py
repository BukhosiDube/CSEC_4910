import pytest

from game.engine import new_game, play_round
from game.payoffs import PD_AXELROD
from game.types import Move
from prompting.templates import load_prompts

C, D = Move.COOPERATE, Move.DEFECT


@pytest.fixture
def prompts():
    return load_prompts("v1")


def make_state(pairs, num_rounds=50):
    """State after playing (subject, opponent) move pairs."""
    state = new_game(num_rounds)
    for subject, opponent in pairs:
        state = play_round(state, subject, opponent, PD_AXELROD)
    return state
