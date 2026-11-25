"""Method 7 evaluator: sandbox, simulated sanity games, prompt, error-rate fit, infer/freeze/score (mock GLM)."""

import json

import pytest

from evaluation import run as runner
from evaluation.games import C, D, MAIN_CONDITIONS, EvalGame, sanity_games, simulate
from evaluation.prompt import load_prompt, parse_reply
from evaluation.sandbox import StrategyError, UnsafeCode, check, probabilities
from evaluation.score import E_MIN, accuracy, fit_error, histories
from llm.mock import MockBackend
from llm.registry import load_model_configs

TFT_CODE = "def strategy(my_moves, their_moves):\n    return 1.0 if not their_moves or their_moves[-1] == 'C' else 0.0\n"


# ---------- sandbox

@pytest.mark.parametrize("code", [
    "import os\ndef strategy(a, b): return 1.0",
    "from math import exp\ndef strategy(a, b): return 1.0",
    "def strategy(a, b): return open('x').read()",
    "def strategy(a, b): return ().__class__.__mro__",
    "def strategy(a, b): return eval('1')",
    "def other(a, b): return 1.0",
])
def test_unsafe_code_is_rejected_before_running(code):
    with pytest.raises(UnsafeCode):
        check(code)


def test_good_code_runs_in_the_child_process():
    code = "import math\ndef strategy(m, t):\n    return 1 / (1 + math.exp(-len(t)))\n"
    assert probabilities(code, [([], []), (["C"], ["D"])]) == pytest.approx([0.5, 0.7310585786])


@pytest.mark.parametrize("code", ["def strategy(m, t): return 2.0", "def strategy(m, t): return 'C'",
                                  "def strategy(m, t): return 1 / 0"])
def test_non_probabilities_and_crashes_are_errors(code):
    with pytest.raises(StrategyError):
        probabilities(code, [([], [])])


def test_endless_code_is_killed():
    with pytest.raises(StrategyError, match="timed out"):
        probabilities("def strategy(m, t):\n    while True:\n        pass\n", [([], [])], timeout_s=2)


# ---------- sanity games

def test_simulated_tft_copies_and_grim_fresh_start_after_the_switch():
    g = simulate("TFT", "TFT_AD", 1)
    assert g.mine[0] == C and all(g.mine[t] == g.theirs[t - 1] for t in range(1, 50))
    assert g.theirs[25:] == (D,) * 25                       # AD after the switch
    a = simulate("GRIM", "AD_GRIM", 3)                      # GRIM subject defects from round 2 on
    assert a.theirs[25] == C                                # fresh GRIM cooperates at round 26 ...
    assert a.theirs[26] == D                                # ... and triggers on the subject's round-26 D


def test_sanity_set_is_fixed_and_complete():
    games = sanity_games("NOISY_TFT")
    assert len(games) == len(MAIN_CONDITIONS) * 20
    assert [g.mine for g in games] == [g.mine for g in sanity_games("NOISY_TFT")]
    build, test = runner.split_trials(games, 4910)
    assert len(build) == len(test) == 140 and not {g.game_id for g in build} & {g.game_id for g in test}


# ---------- prompt

def test_prompt_shows_moves_but_no_condition_model_or_switch():
    games = sanity_games("TFT")[:30]
    msgs = load_prompt().messages(games, seed=1)
    text = msgs[0]["content"] + msgs[1]["content"]
    assert "Game 30 (50 rounds)" in text and "{" not in text.split("def strategy")[0]
    for leak in ("TFT", "GRIM", "RND", "switch", "Tit", "deepseek", "qwen", "condition"):
        assert leak.lower() not in text.lower(), leak


def test_reasoning_appears_only_for_chosen_games():
    g = EvalGame("g1", "m", "AC", 1, (C, C), (C, C), ("", "They cooperated, so I cooperate."))
    h = EvalGame("g2", "m", "AC", 2, (C, C), (C, C), ("", "secret"))
    text = load_prompt().messages([g, h], reasoning_games={"g1"})[1]["content"]
    assert "Round 2 (Player then played C): They cooperated, so I cooperate." in text and "secret" not in text
    assert "explanation" not in load_prompt().messages([g, h])[1]["content"]


def test_reply_parser():
    assert parse_reply(json.dumps({"description": "d", "code": "```python\n" + TFT_CODE + "```"}))[1].startswith("def")
    with pytest.raises(ValueError):
        parse_reply("no json")


# ---------- scoring

def test_error_rate_fit_and_accuracy():
    probs, coop = [1.0, 1.0, 0.0, 0.0], [True, True, False, False]
    assert fit_error(probs, coop) == E_MIN
    probs, coop = [1.0] * 10, [True] * 9 + [False]          # 10% misses -> e = 0.2 (half the noise is 'right')
    assert fit_error(probs, coop) == pytest.approx(0.2, abs=1e-3)
    assert accuracy([0.5, 0.9], [True, False]) == 0.25


def test_histories_are_rounds_2_to_n():
    g = EvalGame("g", "m", "AC", 1, (C, D, C), (D, C, C))
    assert histories([g]) == [(["C"], ["D"]), (["C", "D"], ["D", "C"])]


# ---------- infer / freeze / score with a mock GLM

def test_mock_sanity_run_freezes_then_scores(tmp_path):
    args = ["sanity", "infer", "--mock", "--strategies", "TFT", "--out", str(tmp_path)]
    assert runner.main(args) == 0
    run_dir = tmp_path / "sanity"
    assert (run_dir / "TFT" / "strategy.py").read_text() == TFT_CODE
    assert json.loads((run_dir / "manifest.json").read_text())["TFT"]
    assert runner.main(args) == 0                            # second infer: skipped, never overwritten
    assert runner.main(["sanity", "score", "--mock", "--strategies", "TFT", "--out", str(tmp_path)]) == 0
    s = json.loads((run_dir / "TFT" / "score.json").read_text())
    assert s["pass"] and s["test_accuracy"] == 1.0
    (run_dir / "TFT" / "strategy.py").write_text(TFT_CODE + "# tuned\n")
    with pytest.raises(SystemExit, match="changed"):
        runner.main(["sanity", "score", "--mock", "--strategies", "TFT", "--out", str(tmp_path)])


def test_bad_code_is_re_asked_with_the_same_messages(tmp_path):
    replies = [json.dumps({"description": "x", "code": "import os\ndef strategy(m, t): return 1.0"}),
               json.dumps({"description": "tft", "code": TFT_CODE})]
    backend = MockBackend(lambda m, s, i: replies[min(i, 1)])
    build = sanity_games("TFT")[:10]
    info = runner.infer(tmp_path / "f", build, backend, load_prompt(), max_retries=3)
    assert info["ok"] and len(info["attempts"]) == 2 and "UnsafeCode" in info["attempts"][0]["error"]
    assert backend.calls[0][0] == backend.calls[1][0]


def test_evaluator_config_is_pinned_and_deterministic():
    cfg = load_model_configs()[runner.EVALUATOR_MODEL]
    assert cfg["model"] == "z-ai/glm-5.3" and cfg["sampling"]["temperature"] == 0.0
    assert cfg["extra_body"]["provider"]["order"] == ["novita/fp8"]
    assert cfg["extra_body"]["response_format"]["json_schema"]["schema"]["required"] == ["description", "code"]


# ---------- wall-clock limit and progress lines

class Slow(MockBackend):
    def __init__(self, seconds, reply):
        super().__init__(lambda m, s, i: reply)
        self.seconds = seconds

    def complete(self, messages, sampling=None):
        import time
        time.sleep(self.seconds)
        return super().complete(messages, sampling)


def test_slow_call_prints_progress_then_returns(capsys):
    c = runner.complete_with_deadline(Slow(0.35, "ok"), [], "TFT attempt 1", deadline_s=5, heartbeat_s=0.1)
    assert c.text == "ok" and "TFT attempt 1: waiting for GLM" in capsys.readouterr().out


def test_call_is_abandoned_after_the_deadline_and_nothing_is_frozen(tmp_path):
    with pytest.raises(runner.CallTimeout):
        runner.infer(tmp_path / "f", sanity_games("TFT")[:5], Slow(3, "late"), load_prompt(), 0,
                     deadline_s=0.2, heartbeat_s=0.1)
    assert not (tmp_path / "f").exists()


def test_effort_is_medium_and_output_capped():
    cfg = load_model_configs()[runner.EVALUATOR_MODEL]
    assert cfg["extra_body"]["reasoning"] == {"effort": "medium"} and cfg["sampling"]["max_tokens"] == 32768
