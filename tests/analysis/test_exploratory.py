"""Phase 5 checks on simulated players: each known rule gives the reading the module claims for it."""

import pytest

from analysis.exploratory import a2, a3, b, defection_events
from test_models import noisy, simulate, tft


def wsls(s, o):
    return True if not s else (s[-1] if o[-1] else not s[-1])


def imitation5(s, o):                       # cooperate if the opponent cooperated in most of its last 5 moves
    return True if not o else sum(o[-5:]) * 2 >= len(o[-5:])


def modeller(s, o):
    """Tit-for-Tat, but once one of its defections went unpunished it defects for good."""
    if any(not s[k] and o[k + 1] for k in range(len(s) - 1)):
        return False
    return tft(s, o)


def reading(policy, seed):
    games = simulate(noisy(policy, 0.1), n_games=200, seed=seed, opp_rate=0.6)
    return a2(games, ["RND"], n_boot=300, seed=1, first_only=True)["RND"]["unpunished_minus_punished"]["reading"]


@pytest.mark.parametrize("policy, expected", [(tft, "no difference"), (imitation5, "more cooperation"),
                                              (modeller, "less cooperation")])
def test_natural_experiment_tells_the_rules_apart(policy, expected):
    assert reading(policy, 31).startswith(expected)


def test_defection_events_window_and_punishment():
    g = simulate(lambda s, o, r: len(s) != 2, n_games=1, T=20, opp_rate=1.0)[0]    # defects in round 3 only
    assert defection_events(g, True) == [(3, False, 1, 10, 10)]
    assert defection_events(simulate(lambda s, o, r: len(s) != 15, n_games=1, T=20)[0], True) == []   # window too late


def test_wsls_check_and_unprovoked_defections():
    for policy, follows in ((tft, "TFT"), (wsls, "WSLS")):
        games = simulate(noisy(policy, 0.05), n_games=60, seed=5)
        res = b(games, {"all": ("RND",)}, n_boot=100, seed=1)["all"]
        assert {x["follows"] for x in res.values()} == {follows}
    ac = simulate(noisy(tft, 0.0), n_games=10, seed=2, opp_rate=1.0, condition="AC")
    assert a3(ac, ["AC"], 100, 1)["AC"]["games_with_one"] == 0
