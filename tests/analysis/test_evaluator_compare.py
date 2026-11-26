"""Method 7 comparison on simulated players: a GLM that wrote the true rule ties with it; a useless one loses."""

import json

from analysis.evaluator import GLM, compare, load_folds
from test_models import noisy, simulate, tft


def write_fold(root, name, build, test, p_of, ok=True, version="moves"):
    d = root / "sim" / version / name
    d.mkdir(parents=True)
    (d / "inference.json").write_text(json.dumps({"ok": ok, "build_game_ids": [g.game_id for g in build],
                                                  "description": "d", "attempts": [{}], "cost": 0.0}))
    if ok:
        rows = [{"game_id": g.game_id, "round_number": int(t), "p_coop": p_of(g, t)} for g in test for t in g.rounds]
        (d / "predictions.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
        (d / "score.json").write_text(json.dumps({"error_rate": 0.1}))


def tft_p(g, t):                      # GLM's strategy = TFT with a 10% error rate (P' = 0.95 / 0.05)
    return 0.95 if g.o[t - 2] else 0.05


def test_true_rule_ties_with_tft_and_beats_the_rest(tmp_path):
    games = simulate(noisy(tft, 0.05), n_games=40, seed=21)
    build, test = games[:20], games[20:]
    write_fold(tmp_path, "trials_A", build, test, tft_p)
    write_fold(tmp_path, "trials_B", test, build, lambda g, t: 0.5)           # useless GLM
    write_fold(tmp_path, "loco_X", build, test, tft_p, ok=False)
    write_fold(tmp_path, "trials_A", build, test, tft_p, version="reasoning")
    folds = load_folds(tmp_path)
    report = compare(folds, {g.game_id: g for g in games}, n_boot=200, seed=1)
    pool = report["pools"]["sim"]

    good = summarise_of(pool["trials"]["reasoning"])
    assert good["models"]["TFT"]["verdict"] == "tied"
    assert good["models"]["AD"]["verdict"] == "GLM better"
    assert good["models"][GLM]["accuracy"] > 0.9

    mixed = pool["trials"]["moves"]                     # trials_A good on 20 games, trials_B useless on 20
    assert mixed["folds_with_strategy"] == 2 and summarise_of(mixed)["games"] == 40
    assert summarise_of(mixed)["models"]["TFT"]["verdict"] == "GLM worse"

    loco = pool["leave_one_condition_out"]["moves"]
    assert loco["folds_failed"] == ["loco_X"] and loco["folds_missing"] == 13 and loco["summary"] == {}

    v = pool["trials"]["reasoning_vs_moves"]            # same 20 games, identical predictions there
    assert v["games"] == 20 and v["all rounds"]["reasoning_minus_moves"] == 0


def summarise_of(entry):
    return entry["summary"]["all rounds"]
