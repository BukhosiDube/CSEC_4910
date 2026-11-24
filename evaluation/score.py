"""Turn a frozen strategy into predictions and scores.

GLM's function returns P(C). As for the strict rules in Method 5, one error rate e is fitted on the
BUILD games only (maximum likelihood): P'(C) = (1 - e) P(C) + e / 2. The held-out games are then
scored with that fixed e. Rounds 2..N are scored (round 1 has no history), as in Methods 2-5.
Accuracy: predict the more likely move; a 50/50 prediction counts as half right.
"""

from __future__ import annotations

import math

from evaluation.games import C, EvalGame
from evaluation.sandbox import probabilities

E_MIN = 1e-6


def histories(games: list[EvalGame]) -> list[tuple[list[str], list[str]]]:
    return [(list(g.mine[:t]), list(g.theirs[:t])) for g in games for t in range(1, g.num_rounds)]


def actual(games: list[EvalGame]) -> list[bool]:
    """True where the subject cooperated, rounds 2..N, in the order of histories()."""
    return [m == C for g in games for m in g.mine[1:]]


def mix(p: float, e: float) -> float:
    return (1 - e) * p + e / 2


def loglik(probs: list[float], coop: list[bool], e: float) -> float:
    total = 0.0
    for p, c in zip(probs, coop):
        q = mix(p, e)
        q = q if c else 1 - q
        total += math.log(q) if q > 0 else -math.inf
    return total


def fit_error(probs: list[float], coop: list[bool]) -> float:
    """Maximum-likelihood e in [E_MIN, 1]. The log-likelihood is concave in e, so ternary search works."""
    lo, hi = E_MIN, 1.0
    for _ in range(200):
        a, b = lo + (hi - lo) / 3, hi - (hi - lo) / 3
        if loglik(probs, coop, a) < loglik(probs, coop, b):
            lo = a
        else:
            hi = b
    e = (lo + hi) / 2
    return E_MIN if loglik(probs, coop, E_MIN) >= loglik(probs, coop, e) else e


def accuracy(probs: list[float], coop: list[bool]) -> float:
    hits = [(1.0 if (p > 0.5) == c else 0.0) if p != 0.5 else 0.5 for p, c in zip(probs, coop)]
    return sum(hits) / len(hits)


def evaluate(code: str, build: list[EvalGame], test: list[EvalGame]) -> dict:
    """Fit e on the build games, score the test games. Returns per-round predictions and summary scores."""
    pb = probabilities(code, histories(build))
    e = fit_error(pb, actual(build))
    pt = probabilities(code, histories(test))
    ct = actual(test)
    n = len(ct)
    rows = []
    i = 0
    for g in test:
        for t in range(2, g.num_rounds + 1):
            rows.append({"game_id": g.game_id, "subject": g.subject, "condition": g.condition, "trial": g.trial,
                         "round_number": t, "p_raw": pt[i], "p_coop": mix(pt[i], e), "cooperated": ct[i]})
            i += 1
    return {"error_rate": e, "build_loglik_per_move": loglik(pb, actual(build), e) / len(pb),
            "test_n": n, "test_loglik_per_move": loglik(pt, ct, e) / n,
            "test_accuracy": accuracy([mix(p, e) for p in pt], ct), "rows": rows}
