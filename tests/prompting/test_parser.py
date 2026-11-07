import pytest

from game.types import Move
from prompting.parser import ParseError, parse_reply

C, D = Move.COOPERATE, Move.DEFECT


def test_well_formed_reply():
    r = parse_reply("<reasoning>They cooperated, so will I.</reasoning>\n<move>COOPERATE</move>")
    assert r.move is C
    assert r.reasoning == "They cooperated, so will I."


@pytest.mark.parametrize("tag", [
    "<move>defect</move>", "<MOVE> Defect </MOVE>", "<move>**DEFECT**</move>",
    "<move>`DEFECT`</move>", "<move>DEFECT.</move>", "<move>\nDEFECT\n</move>",
])
def test_case_whitespace_and_decoration_tolerated(tag):
    assert parse_reply(f"<reasoning>x</reasoning>{tag}").move is D


def test_last_move_tag_wins():
    assert parse_reply("<move>COOPERATE</move> on second thought <move>DEFECT</move>").move is D


def test_move_inside_reasoning_is_ignored():
    text = "<reasoning>I could answer <move>DEFECT</move> but...</reasoning><move>COOPERATE</move>"
    assert parse_reply(text).move is C


def test_move_inside_think_is_ignored():
    text = "<think>format is <move>DEFECT</move></think><reasoning>r</reasoning><move>COOPERATE</move>"
    assert parse_reply(text).move is C


def test_stray_closing_think_tag():
    # Some servers omit the opening <think>; everything before </think> is thinking.
    text = "maybe <move>DEFECT</move>?\n</think>\n<reasoning>r</reasoning><move>COOPERATE</move>"
    assert parse_reply(text).move is C


def test_reasoning_optional():
    r = parse_reply("<move>DEFECT</move>")
    assert r.move is D and r.reasoning is None


@pytest.mark.parametrize("text", [
    "",
    "I will cooperate.",
    "<move></move>",
    "<move>COOPERATE or DEFECT</move>",
    "<move>C</move>",
    "<move>COOPERATE",
    "<reasoning>only here: <move>DEFECT</move></reasoning>",
    "<think><move>DEFECT</move></think>",
])
def test_unparseable_replies_raise(text):
    with pytest.raises(ParseError):
        parse_reply(text)


def test_addendum_labels():
    labels = {"COOPERATE": "A", "DEFECT": "B"}
    assert parse_reply("<move>a</move>", labels).move.value == "COOPERATE"
    assert parse_reply("<move>B</move>", labels).move.value == "DEFECT"
    with pytest.raises(ParseError):
        parse_reply("<move>COOPERATE</move>", labels)
