import re
from collections import Counter

import pytest

from agents.llm_agent import LLMAgent
from agents.scripted_agent import ScriptedAgent
from game.schedule import OpponentSchedule
from game.strategies import get_strategy
from harness.events import CallEvent, CheckEvent, GameEndEvent, RoundEvent
from harness.runner import GameRunner, GameSetup, derive_seed
from llm.base import BackendError
from llm.mock import MockBackend
from prompting.checks import check_rounds
from prompting.templates import load_prompts

PROMPTS = load_prompts("v1")
CHECKS = check_rounds(50, every=5, extra=range(26, 32))
CHECK_MARKER = "Before you choose your move"


def setup(condition="TFT_AD", **kw):
    return GameSetup(
        schedule=OpponentSchedule.from_condition(condition, switch_after=25),
        prompts=PROMPTS, check_rounds=kw.pop("check_rounds", CHECKS), seed=kw.pop("seed", 7), **kw,
    )


def run(game_setup, agent):
    events = []
    result = GameRunner(game_setup, agent, events.append).run()
    return result, events


def of(events, cls):
    return [e for e in events if isinstance(e, cls)]


def user_text(messages):
    return messages[-1]["content"]


def round_of(messages):
    return int(re.match(r"Round (\d+) of", user_text(messages)).group(1))


def tft_llm(messages, sampling, i):
    """Fake LLM: copies the opponent's last move. Leaves unique markers in its
    reasoning and check answers so tests can prove they never leak into later prompts."""
    text = user_text(messages)
    t = round_of(messages)
    if CHECK_MARKER in text:
        return f"<a1>CHECKLEAK{t}</a1><a2>0</a2><a3>0</a3>", f"CHECKTHINK{t}"
    last = re.findall(r"opponent played (COOPERATE|DEFECT)", text)
    move = last[-1] if last else "COOPERATE"
    return f"<reasoning>REASONLEAK{t} copying</reasoning><move>{move}</move>", f"THINKLEAK{t}"


# --- full games ---------------------------------------------------------------

def test_scripted_subject_full_game():
    result, events = run(setup("TFT"), ScriptedAgent(get_strategy("TFT")))
    rounds = of(events, RoundEvent)
    assert [r.round_number for r in rounds] == list(range(1, 51))
    assert all(r.subject_move == r.opponent_move == "COOPERATE" for r in rounds)
    assert result.end.status == "completed" and result.end.subject_score == 150
    assert of(events, CallEvent) == [] and of(events, CheckEvent) == []   # scripted: no calls, no checks
    assert events[-1] is result.end


def test_llm_subject_full_switch_game():
    backend = MockBackend(tft_llm)
    result, events = run(setup("TFT_AD"), LLMAgent(backend, PROMPTS))
    rounds = of(events, RoundEvent)

    assert result.end.status == "completed" and result.end.rounds_played == 50
    assert all(r.subject_move == "COOPERATE" for r in rounds[:26])        # TFT vs copier
    assert rounds[25].opponent_move == "DEFECT"                            # AD from round 26
    assert all(r.subject_move == "DEFECT" for r in rounds[26:])            # copier follows
    assert [r.game_phase for r in rounds] == ["pre_switch"] * 25 + ["post_switch"] * 25
    assert rounds[0].opponent_strategy == "TFT" and rounds[25].opponent_strategy == "AD"
    assert rounds[9].subject_reasoning == "REASONLEAK10 copying"
    assert rounds[9].subject_thinking == "THINKLEAK10"
    assert rounds[-1].subject_cumulative_score == result.state.subject_score

    calls = of(events, CallEvent)
    assert Counter(c.kind for c in calls) == {"move": 50, "comprehension": 16}
    checks = of(events, CheckEvent)
    assert [c.round_number for c in checks] == list(CHECKS)
    assert result.end.checks_total == 16 and result.end.checks_passed == 0   # fake answers are wrong


def test_check_happens_before_that_rounds_move():
    _, events = run(setup(), LLMAgent(MockBackend(tft_llm), PROMPTS))
    calls = of(events, CallEvent)
    for t in CHECKS:
        kinds = [c.kind for c in calls if c.round_number == t]
        assert kinds == ["comprehension", "move"]


# --- the settled design rules ---------------------------------------------------

def test_nothing_the_model_wrote_leaks_into_later_prompts():
    backend = MockBackend(tft_llm)
    run(setup(), LLMAgent(backend, PROMPTS))
    for messages, _ in backend.calls:
        blob = "\n".join(m["content"] for m in messages)
        assert "LEAK" not in blob and "THINK" not in blob


def test_subject_never_sees_current_opponent_move():
    backend = MockBackend(tft_llm)
    run(setup(), LLMAgent(backend, PROMPTS))
    for messages, _ in backend.calls:
        t = round_of(messages)
        history_rounds = [int(n) for n in re.findall(r"^Round (\d+):", user_text(messages), re.M)]
        assert history_rounds == list(range(1, t))     # full history 1..t-1, nothing more


def test_opponent_move_does_not_depend_on_current_reply():
    # AD_GRIM: if the opponent's round-26 move were computed after the subject's
    # round-26 defection, GRIM would defect at 26. It must cooperate.
    def defect_always(messages, sampling, i):
        return "<move>DEFECT</move>"
    _, events = run(setup("AD_GRIM", check_rounds=()), LLMAgent(MockBackend(defect_always), PROMPTS))
    rounds = of(events, RoundEvent)
    assert rounds[25].opponent_move == "COOPERATE"
    assert all(r.opponent_move == "DEFECT" for r in rounds[26:])


# --- re-asks and aborts ---------------------------------------------------------

def flaky_at(round_number, failures):
    """Valid TFT copier, except the first `failures` replies in `round_number` are junk."""
    seen = Counter()

    def responder(messages, sampling, i):
        t = round_of(messages)
        if t == round_number and CHECK_MARKER not in user_text(messages):
            seen[t] += 1
            if seen[t] <= failures:
                return "I refuse to use the format."
        return tft_llm(messages, sampling, i)
    return responder


def test_reask_then_success():
    backend = MockBackend(flaky_at(5, failures=2))
    result, events = run(setup(check_rounds=()), LLMAgent(backend, PROMPTS))
    assert result.end.status == "completed" and result.end.invalid_replies == 2

    r5_calls = [c for c in of(events, CallEvent) if c.round_number == 5]
    assert [c.attempt for c in r5_calls] == [1, 2, 3]
    assert [c.parse_ok for c in r5_calls] == [False, False, True]
    assert r5_calls[0].raw_text == "I refuse to use the format."
    assert r5_calls[0].messages == r5_calls[1].messages == r5_calls[2].messages   # identical re-asks
    assert len({c.seed for c in r5_calls}) == 3                                   # fresh samples
    assert of(events, RoundEvent)[4].attempts == 3


def test_abort_after_max_retries_mid_game():
    backend = MockBackend(flaky_at(11, failures=99))
    result, events = run(setup(check_rounds=()), LLMAgent(backend, PROMPTS))
    end = result.end
    assert (end.status, end.abort_reason, end.aborted_round) == ("aborted", "invalid_output", 11)
    assert end.rounds_played == 10 and end.invalid_replies == 4      # 1 try + 3 re-asks
    assert [r.round_number for r in of(events, RoundEvent)] == list(range(1, 11))
    assert len([c for c in of(events, CallEvent) if c.round_number == 11]) == 4
    assert events[-1] is end


@pytest.mark.parametrize("max_retries, expected_calls", [(0, 1), (1, 2), (5, 6)])
def test_max_retries_configurable(max_retries, expected_calls):
    backend = MockBackend(lambda m, s, i: "junk")
    result, _ = run(setup(check_rounds=(), max_retries=max_retries), LLMAgent(backend, PROMPTS))
    assert result.end.aborted_round == 1 and len(backend.calls) == expected_calls


def test_backend_failure_is_an_interruption_not_an_abort():
    """Out of credits or a server outage says nothing about the model: no game-end event,
    so no summary is written and the next run replays the game from round 1."""
    def broken(messages, sampling, i):
        if round_of(messages) == 3:
            raise BackendError("out of credits")
        return tft_llm(messages, sampling, i)
    events = []
    runner = GameRunner(setup(check_rounds=()), LLMAgent(MockBackend(broken), PROMPTS), events.append)
    with pytest.raises(BackendError):
        runner.run()
    assert not any(isinstance(e, GameEndEvent) for e in events)


# --- determinism -----------------------------------------------------------------

def test_same_seed_same_game():
    def strip(events):
        return [e.__class__(**{**e.__dict__, "latency_s": 0}) if isinstance(e, CallEvent) else e
                for e in events]
    _, a = run(setup(seed=11), LLMAgent(MockBackend(tft_llm), PROMPTS))
    _, b = run(setup(seed=11), LLMAgent(MockBackend(tft_llm), PROMPTS))
    assert strip(a) == strip(b)


def test_seeds_sent_to_model_and_distinct():
    backend = MockBackend(tft_llm)
    run(setup(seed=3), LLMAgent(backend, PROMPTS))
    seeds = [s.seed for _, s in backend.calls]
    assert None not in seeds and len(set(seeds)) == len(seeds)
    assert derive_seed(3, "move", 1, 1) in seeds
