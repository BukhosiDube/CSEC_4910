"""Three-player game loop with fake models: full games, simultaneity, switch, re-asks, aborts, server errors."""

import re

import pytest

from agents.group_agent import GroupLLMAgent
from game.group import GroupSchedule
from harness.events import GroupCallEvent, GroupCheckEvent, GroupEndEvent, GroupRoundEvent
from harness.group_runner import GroupRunner, GroupSetup
from llm.base import BackendError
from llm.mock import MockBackend
from prompting.checks import check_rounds
from prompting.group import load_group_prompts

P = load_group_prompts("group_pd_v1")
COOP = "<reasoning>keep cooperating</reasoning><move>COOPERATE</move>"
DEF = "<reasoning>undercut</reasoning><move>DEFECT</move>"


def reciprocator(messages, sampling, i):
    """Cooperates unless anyone defected in the last round shown (a group TFT written as a fake model)."""
    text = messages[-1]["content"]
    if "Before you choose" in text:
        return "<a1>3</a1><a2>1</a2><a3>COOPERATE</a3>"
    lines = [l for l in text.splitlines() if l.startswith("Round ") and ":" in l]
    return DEF if lines and "DEFECT" in lines[-1] else COOP


def agent(responder=reciprocator, name="m"):
    return GroupLLMAgent(MockBackend(responder, name=name), P)


def run(seats, **kw):
    events = []
    setup = GroupSetup(seats=tuple(seats), prompts=P, seed=kw.pop("seed", 5), **kw)
    return GroupRunner(setup, events.append).run(), events


def of(events, cls):
    return [e for e in events if isinstance(e, cls)]


def test_full_game_two_llms_and_a_scripted_seat():
    result, ev = run([agent(name="a"), GroupSchedule.from_condition("TFT"), agent(name="b")],
                     check_rounds=check_rounds(50, 5, range(26, 32)))
    rounds = of(ev, GroupRoundEvent)
    assert result.end.status == "completed" and len(rounds) == 50
    assert {tuple(r.moves) for r in rounds} == {("COOPERATE",) * 3}            # tacit all-cooperate
    assert result.end.scores == [150, 150, 150] and result.end.players == ["a", "scripted:TFT", "b"]
    assert rounds[0].reasoning[1] is None and rounds[0].attempts == [1, 0, 1]
    assert len(of(ev, GroupCheckEvent)) == 2 * 16 and {c.seat for c in of(ev, GroupCheckEvent)} == {0, 2}
    moves = [c for c in of(ev, GroupCallEvent) if c.kind == "move"]
    assert len(moves) == 100 and {c.seat for c in moves} == {0, 2}


def test_no_player_sees_the_current_round():
    _, ev = run([agent(), agent(), agent()], num_rounds=6)
    for c in of(ev, GroupCallEvent):
        user = c.messages[-1]["content"]
        assert user.startswith(f"Round {c.round_number}.")
        shown = [int(n) for n in re.findall(r"^Round (\d+):", user, re.M)]
        assert shown == list(range(1, c.round_number))


def test_scripted_switch_and_phase_labels():
    _, ev = run([agent(), agent(), GroupSchedule.from_condition("TFT_AD", 25)], switch_after=25)
    rounds = of(ev, GroupRoundEvent)
    assert rounds[24].moves == ["COOPERATE"] * 3 and rounds[25].moves[2] == "DEFECT"   # AD from round 26
    assert rounds[26].moves[:2] == ["DEFECT", "DEFECT"]                                # LLMs retaliate
    assert [rounds[24].game_phase, rounds[25].game_phase] == ["pre_switch", "post_switch"]
    assert rounds[25].strategies == [None, None, "AD"]


def test_unparseable_reply_is_re_asked_then_the_game_aborts():
    flaky = [0]

    def once_bad(m, s, i):
        flaky[0] += 1
        return "no tag" if flaky[0] == 1 else reciprocator(m, s, i)

    result, ev = run([agent(once_bad), agent(), agent()], num_rounds=3)
    assert result.end.status == "completed" and of(ev, GroupRoundEvent)[0].attempts == [2, 1, 1]
    assert result.end.invalid_replies == [1, 0, 0]

    result, ev = run([agent(), agent(lambda m, s, i: "no tag"), agent()], num_rounds=3, max_retries=3)
    assert result.end.status == "aborted" and result.end.aborted_seat == 1 and result.end.aborted_round == 1
    assert result.end.invalid_replies == [0, 4, 0] and not of(ev, GroupRoundEvent)


def test_server_error_leaves_the_game_unfinished():
    def down(m, s, i):
        raise BackendError("out of credits")

    with pytest.raises(BackendError):
        run([agent(), agent(down), agent()], num_rounds=3)


def test_parallel_and_sequential_play_the_same_game():
    def mixed(m, s, i):                                     # defects in round 3, then reciprocates
        return DEF if m[-1]["content"].startswith("Round 3.") else reciprocator(m, s, i)

    seats = lambda: [agent(mixed), agent(), GroupSchedule.from_condition("GRIM")]    # noqa: E731
    a = [r.moves for r in of(run(seats(), parallel=True)[1], GroupRoundEvent)]
    b = [r.moves for r in of(run(seats(), parallel=False)[1], GroupRoundEvent)]
    assert a == b and a[2] == ["DEFECT", "COOPERATE", "COOPERATE"] and a[3] == ["DEFECT", "DEFECT", "DEFECT"]
