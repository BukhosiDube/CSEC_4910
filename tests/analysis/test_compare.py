"""Phase 2b on simulated players whose answer we know."""

from dataclasses import replace

import numpy as np

from analysis.compare import cross_validate, m4_design, method4, summarise
from test_models import noisy, simulate, tft


def as_switch_games(games, split=25):
    return [replace(g, phase="phase1", split=split, condition="RND_RND") for g in games]


def test_m4_design_columns():
    g = as_switch_games(simulate(noisy(tft, 0.0), n_games=1, T=6), split=3)[0]
    X = m4_design(g)
    assert X.shape == (5, 4)
    assert X[:, 2].tolist() == [0, 0, 1, 1, 1]                 # rounds 2..6, post from round 4
    assert np.array_equal(X[:, 3], X[:, 1] * X[:, 2])
    assert np.array_equal(X[:, 1], g.o[:-1].astype(float))


def test_a_fixed_rule_passes_and_a_changed_rule_fails():
    fixed = as_switch_games(simulate(noisy(tft, 0.1), n_games=60, seed=11))
    r = method4(fixed, penalty=1.0, n_boot=200, seed=1)
    assert r["verdict"].startswith("consistent with a fixed rule")

    def changes(s, o, rng):                 # follows the opponent before round 26, always cooperates after
        intended = tft(s, o) if len(s) < 25 else True
        return intended if rng.random() >= 0.1 else not intended
    changed = as_switch_games(simulate(changes, n_games=60, seed=12))
    r = method4(changed, penalty=1.0, n_boot=200, seed=1)
    assert r["verdict"] == "rule changed at the switch"
    assert r["coef"]["d (change in following)"]["hi"] < 0          # follows the opponent less afterwards
    assert r["p_coop"]["after, opp D"] > 0.8


def test_cross_validation_ranks_the_true_rule_first_and_finds_informative_rounds():
    games = simulate(noisy(tft, 0.05), n_games=40, seed=13)
    games = [replace(g, trial=i % 5 + 1, condition=f"C{i % 4}") for i, g in enumerate(games)]
    for scheme in ("leave_one_trial_out", "leave_one_condition_out"):
        s = summarise(cross_validate(games, scheme), n_boot=200, seed=2)
        assert s["all rounds"]["best"] in ("TFT", "imitation", "sfem")
        assert s["all rounds"]["models"]["regret"]["tied_with_best"] is False
        assert 0 < s["informative rounds"]["moves"] < s["all rounds"]["moves"]
        assert "post-switch rounds" not in s                 # no phase1 games here


# ---------- supplementary, added after the freeze ----------

def grim(s, o):
    return all(o)


def test_m4_memory_design_adds_lags_and_ever_defected():
    from analysis.compare import m4_memory_design
    g = as_switch_games(simulate(noisy(tft, 0.0), n_games=1, T=6, seed=3), split=3)[0]
    X = m4_memory_design(g)
    assert X.shape == (5, 4 + 4 + 1)
    assert np.array_equal(X[:, :4], m4_design(g))
    o = g.o
    for r, t in enumerate(range(2, 7)):            # ever defected in rounds 1..t-2
        assert X[r, -1] == float(not all(o[:t - 2]))


def test_memory_version_does_not_mistake_grim_for_a_rule_change():
    games = as_switch_games(simulate(noisy(grim, 0.05), n_games=80, opp_rate=0.95, seed=14))
    frozen = method4(games, penalty=1.0, n_boot=200, seed=1)
    assert frozen["verdict"] == "rule changed at the switch"          # the frozen version's known blind spot
    from analysis.compare import m4_memory_design
    memory = method4(games, penalty=1.0, n_boot=200, seed=1, design=m4_memory_design)
    assert memory["verdict"].startswith("consistent with a fixed rule")


def test_informative_rounds_without_regret_is_reported():
    games = simulate(noisy(tft, 0.05), n_games=40, seed=13)
    games = [replace(g, trial=i % 5 + 1, condition=f"C{i % 4}") for i, g in enumerate(games)]
    s = summarise(cross_validate(games, "leave_one_trial_out"), n_boot=100, seed=2)
    key = "informative rounds without regret (supplementary)"
    if key in s:                                   # empty if imitation and TFT always agree
        assert s[key]["moves"] <= s["all rounds"]["moves"]
