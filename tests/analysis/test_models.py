"""Phase 2a: each model must recover a strategy we simulated ourselves (Methods doc: sanity checks)."""

import math
import random

import numpy as np
import pytest

from analysis.models import (FTPL, SFEM, ConstantRate, GameData, Imitation, ImitationCV, StrictRule,
                             lag_features, regret_gap, rule_moves, score)

PD = (3.0, 0.0, 5.0, 1.0)


def simulate(policy, n_games=80, T=50, opp_rate=0.5, seed=0, condition="RND"):
    """policy(s_hist, o_hist, rng) -> True for C. Opponent cooperates at random with opp_rate."""
    rng = random.Random(seed)
    games = []
    for i in range(n_games):
        s, o = [], []
        for _ in range(T):
            move = policy(s, o, rng)
            o.append(rng.random() < opp_rate)
            s.append(move)
        games.append(GameData(np.array(s), np.array(o), PD, "sim", condition, "phase0", i + 1, T // 2, f"g{i}"))
    return games


def noisy(rule, eps):
    def policy(s, o, rng):
        intended = rule(s, o)
        return intended if rng.random() >= eps else not intended
    return policy


def tft(s, o):
    return True if not o else o[-1]


def ftpl_policy(tau, gamma=1.0):
    def policy(s, o, rng):
        gap = 0.0
        for move in o:
            gap = gamma * gap + (PD[0] - PD[2] if move else PD[1] - PD[3])
        return rng.random() < 1 / (1 + math.exp(-gap / tau))
    return policy


# ---------- rules and features ----------

def test_rule_moves_by_hand():
    s = np.array([True, True, False, False, True])
    o = np.array([True, False, True, True, False])
    g = GameData(s, o, PD, "m", "c", "phase0", 1, 2, "x")
    assert rule_moves("TFT", g).tolist() == [True, False, True, True]
    assert rule_moves("GRIM", g).tolist() == [True, False, False, False]
    # WSLS: after opp C (win) repeat own move, after opp D (loss) switch
    assert rule_moves("WSLS", g).tolist() == [True, False, False, False]


def test_lag_features_code_missing_history_as_zero():
    g = GameData(np.ones(4, bool), np.array([True, False, True, True]), PD, "m", "c", "phase0", 1, 2, "x")
    X = lag_features(g, 2)
    assert X.tolist() == [[1, 0], [-1, 1], [1, -1]]     # rounds 2, 3, 4


def test_regret_gap_with_and_without_discount():
    d = np.array([[-2.0, -1.0, -2.0]])       # opponent C, D, C
    assert regret_gap(d, 1.0).tolist() == [[-2.0, -3.0]]
    assert regret_gap(d, 0.5).tolist() == [[-2.0, -2.0]]   # 0.5 * -2 - 1


# ---------- recovery ----------

def test_strict_rule_recovers_the_error_rate():
    games = simulate(noisy(tft, 0.05))
    assert StrictRule("TFT").fit(games).eps == pytest.approx(0.05, abs=0.015)
    assert StrictRule("AD").fit(games).eps > 0.4


def test_sfem_finds_the_rule_and_the_mixture():
    games = simulate(noisy(tft, 0.05), n_games=40, seed=1) + \
        simulate(noisy(lambda s, o: False, 0.05), n_games=40, seed=2)
    m = SFEM().fit(games)
    p = m.params()
    assert p["share_TFT"] == pytest.approx(0.5, abs=0.05)
    assert p["share_AD"] == pytest.approx(0.5, abs=0.05)
    assert p["epsilon"] == pytest.approx(0.05, abs=0.015)


def test_sfem_window_uses_only_those_rounds():
    # TFT before round 26, always-D from round 26
    def policy(s, o, rng):
        return tft(s, o) if len(s) < 25 else False
    games = simulate(policy, n_games=30, seed=3)
    assert SFEM(window=(2, 25)).fit(games).params()["share_TFT"] > 0.95
    post = SFEM(window=(26, 50)).fit(games).params()
    # once a random opponent has defected, GRIM and AD play identically: only their sum is identified
    assert post["share_AD"] + post["share_GRIM"] > 0.95


def test_imitation_recovers_last_move_copying_and_picks_k1():
    games = simulate(noisy(tft, 0.05))
    m = ImitationCV().fit(games)
    p = m.params()
    assert m.K == 1
    assert p["beta_1"] > 2.5


def test_imitation_recovers_a_two_lag_rule():
    beta = (0.0, 1.5, 1.5)

    def policy(s, o, rng):
        x = beta[0] + sum(beta[k] * (0 if len(o) < k else (1 if o[-k] else -1)) for k in (1, 2))
        return rng.random() < 1 / (1 + math.exp(-x))
    games = simulate(policy, n_games=150, seed=4)
    m = ImitationCV().fit(games)
    assert m.K >= 2
    assert m.params()["beta_1"] == pytest.approx(1.5, abs=0.35)
    assert m.params()["beta_2"] == pytest.approx(1.5, abs=0.35)


def test_penalty_shrinks_coefficients_under_perfect_separation():
    games = simulate(lambda s, o, rng: tft(s, o), n_games=20, seed=5)    # noise-free: separable
    loose, tight = Imitation(1, 1e-3).fit(games), Imitation(1, 10.0).fit(games)
    assert np.isfinite(loose.beta).all()
    assert abs(tight.params()["beta_1"]) < abs(loose.params()["beta_1"])


def test_ftpl_recovers_tau():
    games = simulate(ftpl_policy(tau=4.0), n_games=150, seed=6)
    assert FTPL().fit(games).params()["tau"] == pytest.approx(4.0, rel=0.3)


def test_recency_ftpl_recovers_gamma_and_tau():
    games = simulate(ftpl_policy(tau=1.0, gamma=0.6), n_games=200, seed=7)
    p = FTPL(recency=True).fit(games).params()
    assert p["gamma"] == pytest.approx(0.6, abs=0.15)
    assert p["tau"] == pytest.approx(1.0, rel=0.4)


def test_true_model_scores_best_out_of_sample():
    train = simulate(noisy(tft, 0.1), seed=8)
    test = simulate(noisy(tft, 0.1), seed=9)
    ll = {m.name: score(m.fit(train), test)["log_lik"]
          for m in (ConstantRate(), StrictRule("TFT"), StrictRule("AD"), FTPL())}
    assert max(ll, key=ll.get) == "TFT"


def test_predictions_are_probabilities_of_the_right_length():
    games = simulate(noisy(tft, 0.1), n_games=10, T=20, seed=10)
    for m in (ConstantRate(), StrictRule("GRIM"), ImitationCV(n_folds=2), FTPL(), FTPL(True), SFEM()):
        for p, g in zip(m.fit(games).predict(games), games):
            assert len(p) == len(g.y) and np.all((p >= 0) & (p <= 1))


def test_a_fifty_fifty_prediction_counts_as_half_a_hit():
    from analysis.models import hits
    y = np.array([True, False, True, False])
    assert hits(np.array([0.5, 0.5, 0.9, 0.1]), y) == 3.0
    assert hits(np.array([0.4999, 0.5001, 0.5, 0.5]), y) == 1.0
