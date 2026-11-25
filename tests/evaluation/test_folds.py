"""Method 7 main-study folds, and main infer/score end to end with a mock GLM on fake logged games."""

import dataclasses
import json

import pytest

from evaluation import games as games_mod
from evaluation import run as runner
from evaluation.folds import main_folds, reasoning_choice
from evaluation.games import FIXED_CONDITIONS, MAIN_CONDITIONS, SWITCH_CONDITIONS, sanity_games


def fake_logged():
    """Two 'models' that are really TFT and GRIM, with a reasoning text per round."""
    out = []
    for model, rule in (("m-tft", "TFT"), ("m-grim", "GRIM")):
        for g in sanity_games(rule):
            out.append(dataclasses.replace(g, game_id=f"{model}-{g.game_id}", subject=model,
                                           reasoning=tuple(f"reason {t}" for t in range(1, 51))))
    return out


FAKE = fake_logged()


def test_68_folds_with_the_right_build_and_test_sets():
    folds = main_folds(FAKE)
    assert len(folds) == 2 * 2 * 17
    by = {f.fold_id: f for f in folds}
    loco = by["m-tft/moves/loco_RND75"]
    assert {g.condition for g in loco.test} == {"RND75"} and "RND75" not in {g.condition for g in loco.build}
    fs = by["m-grim/moves/fixed_to_switch"]
    assert {g.condition for g in fs.build} == set(FIXED_CONDITIONS)
    assert {g.condition for g in fs.test} == set(SWITCH_CONDITIONS)
    a, b = by["m-tft/moves/trials_A"], by["m-tft/moves/trials_B"]
    assert a.build == b.test and a.test == b.build and len(a.build) == 140
    assert all(f.reasoning_games == frozenset() for f in folds if f.version == "moves")
    assert all(not ({g.game_id for g in f.test} & {g.game_id for g in f.build}) for f in folds)


def test_reasoning_games_are_two_build_games_per_condition_and_stable():
    folds = {f.fold_id: f for f in main_folds(FAKE)}
    f = folds["m-tft/reasoning/loco_AC"]
    build_ids = {g.game_id for g in f.build}
    assert len(f.reasoning_games) == 2 * 13 and f.reasoning_games <= build_ids
    g = folds["m-tft/reasoning/loco_AD"]
    shared = {x for x in f.reasoning_games if "-AC-" not in x and "-AD-" not in x}
    assert shared <= g.reasoning_games                       # same games chosen wherever available
    for x in folds["m-tft/reasoning/trials_A"].reasoning_games:
        assert x in {g.game_id for g in folds["m-tft/reasoning/trials_A"].build}


def test_reasoning_prompt_is_much_longer_only_for_the_reasoning_version():
    from evaluation.prompt import load_prompt
    folds = {f.fold_id: f for f in main_folds(FAKE)}
    p = load_prompt()
    m = p.messages(list(folds["m-tft/moves/loco_AC"].build))[1]["content"]
    r = p.messages(list(folds["m-tft/reasoning/loco_AC"].build), folds["m-tft/reasoning/loco_AC"].reasoning_games)[1]["content"]
    assert "reason 7" not in m and "Round 7 (Player then played" in r


def test_main_infer_then_score_with_mock(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(games_mod, "from_logged", lambda root, experiment="main_api": FAKE)
    base = ["--mock", "--out", str(tmp_path), "--models", "m-tft", "--versions", "moves",
            "--folds", "loco_AC", "trials_A", "--concurrency", "2"]
    assert runner.main(["main", "infer", *base]) == 0
    manifest = json.loads((tmp_path / "main" / "manifest.json").read_text())
    assert set(manifest) == {"m-tft/moves/loco_AC", "m-tft/moves/trials_A"}
    assert runner.main(["main", "infer", *base]) == 0       # nothing left to do, nothing overwritten
    assert "0 to do" in capsys.readouterr().out
    assert runner.main(["main", "score", *base]) == 0
    s = json.loads((tmp_path / "main" / "m-tft" / "moves" / "trials_A" / "score.json").read_text())
    assert s["test_accuracy"] == 1.0                         # mock answers TFT; the fake subject is TFT
    rows = (tmp_path / "main" / "m-tft" / "moves" / "loco_AC" / "predictions.jsonl").read_text().splitlines()
    assert len(rows) == 20 * 49 and json.loads(rows[0])["condition"] == "AC"


def test_cost_cap_stops_new_folds(tmp_path, monkeypatch):
    monkeypatch.setattr(games_mod, "from_logged", lambda root, experiment="main_api": FAKE)
    from llm.mock import MockBackend

    class Costly(MockBackend):
        def complete(self, messages, sampling=None):
            c = super().complete(messages, sampling)
            return dataclasses.replace(c, usage={"cost": 1.0})
    monkeypatch.setattr(runner, "MockBackend", lambda responder, name: Costly(responder, name=name))
    code = runner.main(["main", "infer", "--mock", "--out", str(tmp_path), "--models", "m-tft", "--versions",
                        "moves", "--concurrency", "1", "--max-cost", "2"])
    assert code == 1 and len(list((tmp_path / "main").rglob("strategy.py"))) == 2
