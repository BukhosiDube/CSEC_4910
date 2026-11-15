"""Phase 2a: the candidate models of how a subject chooses its move (Methods doc, Methods 2 to 5).

Every model gives P(subject cooperates in round t | everything before round t) for rounds 2..T of a
game, and is fitted on a list of games. Implementation details are the ones frozen in
docs/analysis_changes.md ("Frozen: 2026-11-15"):

  ConstantRate   baseline: always the overall cooperation rate
  StrictRule     TFT, GRIM, AC, AD or WSLS, playing its move with probability 1 - epsilon
  Imitation      L2 logistic regression on the opponent's last K moves (+1 = C, -1 = D, 0 = before round 1)
  ImitationCV    Imitation with K (1..5) and the penalty chosen by 5-fold cross-validation over games
  FTPL           regret: P(C) = sigmoid((U(C) - U(D)) / tau); recency=True adds a discount gamma
  SFEM           each game follows one strict rule; rule shares and a shared error rate by EM

"C" in Stag Hunt / Matching Pennies data means the subject chose A; payoffs come from each game's spec.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from analysis.load import Game

EPS_MIN, EPS_MAX = 1e-4, 0.5
RULES = ("TFT", "GRIM", "AC", "AD", "WSLS")
PENALTIES = (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0)
MAX_K = 5


# ---------------------------------------------------------------- data

@dataclass(frozen=True)
class GameData:
    """One game as arrays. s[i], o[i]: did the subject / opponent cooperate in round i+1."""
    s: np.ndarray
    o: np.ndarray
    payoffs: tuple[float, float, float, float]   # R (both C), S (I C, they D), T (I D, they C), P (both D)
    model: str
    condition: str
    phase: str
    trial: int
    split: int                                   # last round before the switch (or half way)
    game_id: str

    @property
    def y(self) -> np.ndarray:
        """The moves to predict: rounds 2..T."""
        return self.s[1:]

    @property
    def rounds(self) -> np.ndarray:
        """Round numbers of y (2..T)."""
        return np.arange(2, len(self.s) + 1)


def to_data(games: Sequence[Game]) -> list[GameData]:
    out = []
    for g in games:
        if not g.completed:
            continue
        r, s_, t, p = g.summary["spec"]["payoffs"]
        out.append(GameData(np.array(g.subject_c, dtype=bool), np.array(g.opponent_c, dtype=bool),
                            (float(r), float(s_), float(t), float(p)), g.model, g.condition, g.phase,
                            g.trial, g.split, g.summary["game_id"]))
    return out


def log_lik(p: np.ndarray, y: np.ndarray) -> float:
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return float(np.sum(np.where(y, np.log(p), np.log1p(-p))))


def hits(p: np.ndarray, y: np.ndarray) -> float:
    """Correct predictions; a prediction of exactly 50% picks neither move and counts as half."""
    return float(np.sum(np.where(p == 0.5, 0.5, (p > 0.5) == y)))


def score(model, games: Sequence[GameData]) -> dict:
    """Log-likelihood (total and per round) and accuracy of a fitted model on some games."""
    preds = model.predict(games)
    ll = sum(log_lik(p, g.y) for p, g in zip(preds, games))
    n = sum(len(g.y) for g in games)
    correct = sum(hits(p, g.y) for p, g in zip(preds, games))
    return {"log_lik": ll, "rounds": n, "ll_per_round": ll / n if n else math.nan,
            "accuracy": correct / n if n else math.nan}


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -500, 500)))


def _golden(f, lo: float, hi: float, tol: float = 1e-4) -> float:
    """Minimise a function of one variable on [lo, hi] (assumed unimodal)."""
    g = (math.sqrt(5) - 1) / 2
    a, b = lo, hi
    c, d = b - g * (b - a), a + g * (b - a)
    fc, fd = f(c), f(d)
    while b - a > tol:
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - g * (b - a)
            fc = f(c)
        else:
            a, c, fc = c, d, fd
            d = a + g * (b - a)
            fd = f(d)
    return (a + b) / 2


# ---------------------------------------------------------------- baselines and strict rules

class ConstantRate:
    name = "constant"
    n_params = 1

    def fit(self, games):
        n = sum(len(g.y) for g in games)
        self.p = float(np.clip(sum(int(g.y.sum()) for g in games) / n, 1e-6, 1 - 1e-6))
        return self

    def predict(self, games):
        return [np.full(len(g.y), self.p) for g in games]

    def params(self):
        return {"p": self.p}


def rule_moves(rule: str, g: GameData) -> np.ndarray:
    """What the rule plays in rounds 2..T (True = C), given the real history of this game."""
    T = len(g.s)
    if rule == "AC":
        return np.ones(T - 1, dtype=bool)
    if rule == "AD":
        return np.zeros(T - 1, dtype=bool)
    if rule == "TFT":                     # copy the opponent's previous move
        return g.o[:-1].copy()
    if rule == "GRIM":                    # C until the opponent has defected in any earlier round
        return np.cumsum(~g.o[:-1]) == 0
    if rule == "WSLS":                    # win (opponent cooperated: payoff R or T) -> stay, else switch
        return np.where(g.o[:-1], g.s[:-1], ~g.s[:-1])
    raise ValueError(f"unknown rule {rule}")


class StrictRule:
    n_params = 1

    def __init__(self, rule: str):
        self.rule = rule
        self.name = rule

    def fit(self, games):
        miss = sum(int(np.sum(rule_moves(self.rule, g) != g.y)) for g in games)
        n = sum(len(g.y) for g in games)
        self.eps = float(np.clip(miss / n, EPS_MIN, EPS_MAX))
        return self

    def predict(self, games):
        return [np.where(rule_moves(self.rule, g), 1 - self.eps, self.eps) for g in games]

    def params(self):
        return {"epsilon": self.eps}


# ---------------------------------------------------------------- imitation (Method 2)

def lag_features(g: GameData, K: int) -> np.ndarray:
    """Rows = rounds 2..T; column k-1 = opponent's move k rounds back (+1 C, -1 D, 0 before round 1)."""
    T = len(g.s)
    o = np.where(g.o, 1.0, -1.0)
    X = np.zeros((T - 1, K))
    for t in range(2, T + 1):          # round t, row t-2
        for k in range(1, K + 1):
            if t - k >= 1:
                X[t - 2, k - 1] = o[t - k - 1]
    return X


def fit_logistic(X: np.ndarray, y: np.ndarray, penalty: float, iters: int = 100) -> np.ndarray:
    """L2-penalised logistic regression by Newton's method; column 0 (intercept) is not penalised.
    Minimises -log-likelihood + penalty/2 * |beta[1:]|^2."""
    beta = np.zeros(X.shape[1])
    pen = np.full(X.shape[1], penalty)
    pen[0] = 1e-8                       # tiny, keeps the Hessian invertible under separation
    for _ in range(iters):
        p = _sigmoid(X @ beta)
        grad = X.T @ (p - y) + pen * beta
        H = (X * (p * (1 - p))[:, None]).T @ X + np.diag(pen)
        step = np.linalg.solve(H, grad)
        beta -= step
        if np.max(np.abs(step)) < 1e-8:
            break
    return beta


class Imitation:
    def __init__(self, K: int, penalty: float):
        self.K, self.penalty = K, penalty
        self.name = "imitation"
        self.n_params = K + 1

    def _design(self, games):
        X = np.vstack([lag_features(g, self.K) for g in games])
        return np.hstack([np.ones((len(X), 1)), X])

    def fit(self, games):
        y = np.concatenate([g.y for g in games]).astype(float)
        self.beta = fit_logistic(self._design(games), y, self.penalty)
        return self

    def predict(self, games):
        return [_sigmoid(np.hstack([np.ones((len(g.y), 1)), lag_features(g, self.K)]) @ self.beta) for g in games]

    def params(self):
        return {"K": self.K, "penalty": self.penalty, "intercept": float(self.beta[0]),
                **{f"beta_{k}": float(self.beta[k]) for k in range(1, self.K + 1)}}


def game_folds(games: Sequence[GameData], n_folds: int, seed: int) -> list[list[int]]:
    """Split game indices into folds at random (fixed seed), so a game is never split."""
    idx = list(range(len(games)))
    random.Random(seed).shuffle(idx)
    return [idx[f::n_folds] for f in range(n_folds)]


class ImitationCV:
    """Imitation with K and the penalty chosen by cross-validation over whole games."""
    name = "imitation"

    def __init__(self, ks=range(1, MAX_K + 1), penalties=PENALTIES, n_folds: int = 5, seed: int = 4910):
        self.ks, self.penalties, self.n_folds, self.seed = tuple(ks), tuple(penalties), n_folds, seed

    def fit(self, games):
        folds = game_folds(games, self.n_folds, self.seed)
        self.cv = {}
        for K in self.ks:
            for pen in self.penalties:
                ll = 0.0
                for f in folds:
                    held = set(f)
                    train = [g for i, g in enumerate(games) if i not in held]
                    test = [games[i] for i in f]
                    ll += score(Imitation(K, pen).fit(train), test)["log_lik"]
                self.cv[(K, pen)] = ll
        self.K, self.penalty = max(self.cv, key=lambda k: (self.cv[k], -k[0], k[1]))  # ties: smaller K, more penalty
        self.inner = Imitation(self.K, self.penalty).fit(games)
        self.n_params = self.inner.n_params
        return self

    def predict(self, games):
        return self.inner.predict(games)

    def params(self):
        return self.inner.params()


# ---------------------------------------------------------------- regret (Method 3)

def _regret_matrix(games: Sequence[GameData]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For each game: d[s] = payoff(C, opp_s) - payoff(D, opp_s), padded to a matrix, plus y and mask."""
    T = max(len(g.s) for g in games)
    d = np.zeros((len(games), T))
    y = np.zeros((len(games), T - 1), dtype=bool)
    mask = np.zeros((len(games), T - 1), dtype=bool)
    for i, g in enumerate(games):
        R, S, Tp, P = g.payoffs
        d[i, :len(g.s)] = np.where(g.o, R - Tp, S - P)
        y[i, :len(g.y)] = g.y
        mask[i, :len(g.y)] = True
    return d, y, mask


def regret_gap(d: np.ndarray, gamma: float) -> np.ndarray:
    """U_t(C) - U_t(D) for rounds 2..T: discounted sum of d over rounds before t (gamma = 1: plain sum)."""
    out = np.zeros((d.shape[0], d.shape[1] - 1))
    acc = np.zeros(d.shape[0])
    for t in range(1, d.shape[1]):     # round t+1 sees rounds 1..t
        acc = gamma * acc + d[:, t - 1]
        out[:, t - 1] = acc
    return out


class FTPL:
    LOG_TAU = (-6.0, 10.0)           # tau from 0.0025 (always the leader) to 22,000 (a coin flip)

    def __init__(self, recency: bool = False):
        self.recency = recency
        self.name = "regret_recency" if recency else "regret"
        self.n_params = 2 if recency else 1

    @staticmethod
    def _nll(gap, y, mask, log_tau):
        p = np.clip(_sigmoid(gap / math.exp(log_tau)), 1e-12, 1 - 1e-12)
        return -float(np.sum(np.where(y, np.log(p), np.log1p(-p))[mask]))

    def _best_tau(self, gap, y, mask):
        lt = _golden(lambda v: self._nll(gap, y, mask, v), *self.LOG_TAU)
        return lt, self._nll(gap, y, mask, lt)

    def fit(self, games):
        d, y, mask = _regret_matrix(games)
        if not self.recency:
            self.gamma = 1.0
            self.log_tau, _ = self._best_tau(regret_gap(d, 1.0), y, mask)
            return self
        grid = np.linspace(0.0, 1.0, 41)
        fits = [self._best_tau(regret_gap(d, gm), y, mask) for gm in grid]
        j = int(np.argmin([f[1] for f in fits]))
        lo, hi = grid[max(j - 1, 0)], grid[min(j + 1, len(grid) - 1)]
        self.gamma = _golden(lambda gm: self._best_tau(regret_gap(d, gm), y, mask)[1], lo, hi)
        self.log_tau, _ = self._best_tau(regret_gap(d, self.gamma), y, mask)
        return self

    def predict(self, games):
        d, _, mask = _regret_matrix(games)
        p = _sigmoid(regret_gap(d, self.gamma) / math.exp(self.log_tau))
        return [p[i, :len(g.y)] for i, g in enumerate(games)]

    def params(self):
        out = {"tau": math.exp(self.log_tau)}
        if self.recency:
            out["gamma"] = self.gamma
        return out


# ---------------------------------------------------------------- SFEM (Method 4)

class SFEM:
    """Strategy frequency estimation: each game is played by one strict rule (unknown), with one error
    rate shared by all rules. `window` limits the rounds used, e.g. (2, 25) or (26, 50)."""
    name = "sfem"

    def __init__(self, rules=RULES, window: tuple[int, int] | None = None, iters: int = 500):
        self.rules, self.window, self.iters = tuple(rules), window, iters
        self.n_params = len(self.rules)       # shares (sum to 1) + epsilon

    def _counts(self, games):
        """matches[g, k], rounds[g]: how often game g's moves agree with rule k, within the window."""
        m = np.zeros((len(games), len(self.rules)))
        n = np.zeros(len(games))
        for i, g in enumerate(games):
            keep = np.ones(len(g.y), dtype=bool) if self.window is None else \
                (g.rounds >= self.window[0]) & (g.rounds <= self.window[1])
            n[i] = keep.sum()
            for k, rule in enumerate(self.rules):
                m[i, k] = np.sum((rule_moves(rule, g) == g.y)[keep])
        return m, n

    def fit(self, games):
        m, n = self._counts(games)
        K = len(self.rules)
        self.shares, self.eps = np.full(K, 1 / K), 0.1
        for _ in range(self.iters):
            loglik = m * math.log(1 - self.eps) + (n[:, None] - m) * math.log(self.eps)
            logpost = loglik + np.log(np.maximum(self.shares, 1e-300))
            logpost -= logpost.max(axis=1, keepdims=True)
            r = np.exp(logpost)
            r /= r.sum(axis=1, keepdims=True)
            shares = r.mean(axis=0)
            eps = float(np.clip(np.sum(r * (n[:, None] - m)) / np.sum(r * n[:, None]), EPS_MIN, EPS_MAX))
            done = np.max(np.abs(shares - self.shares)) < 1e-10 and abs(eps - self.eps) < 1e-12
            self.shares, self.eps = shares, eps
            if done:
                break
        self.responsibilities = r
        return self

    def predict(self, games):
        """Sequential mixture: P(C_t) = sum_k P(rule k | this game's rounds before t) * P_k(C_t)."""
        out = []
        le, l1 = math.log(self.eps), math.log(1 - self.eps)
        for g in games:
            moves = np.array([rule_moves(rule, g) for rule in self.rules])        # K x (T-1)
            logw = np.log(np.maximum(self.shares, 1e-300)).copy()
            p = np.zeros(len(g.y))
            for t in range(len(g.y)):
                w = np.exp(logw - logw.max())
                w /= w.sum()
                p[t] = float(np.sum(w * np.where(moves[:, t], 1 - self.eps, self.eps)))
                logw += np.where(moves[:, t] == g.y[t], l1, le)
            out.append(p)
        return out

    def params(self):
        return {"epsilon": self.eps, **{f"share_{r}": float(s) for r, s in zip(self.rules, self.shares)}}


# Which of the study's hypotheses each model stands for (reports are grouped by this).
HYPOTHESES = {
    "1. Imitation": ("imitation",),
    "2. Regret minimisation": ("regret", "regret_recency"),
    "3. Fixed heuristic": ("TFT", "GRIM", "WSLS", "AC", "AD", "sfem"),
    "Baseline": ("constant",),
}
LABELS = {"imitation": "Imitation (opponent's last K moves)", "regret": "Regret (FTPL)",
          "regret_recency": "Regret, recency-weighted", "TFT": "Tit-for-Tat (= copy last move)",
          "GRIM": "GRIM trigger", "WSLS": "Win-stay, lose-shift", "AC": "Always cooperate",
          "AD": "Always defect", "sfem": "SFEM (best of the 5 rules per game)",
          "constant": "Overall cooperation rate"}


def candidate_models() -> list:
    """Every model Phase 2 compares, unfitted."""
    return [ConstantRate(), *[StrictRule(r) for r in RULES], ImitationCV(), FTPL(), FTPL(recency=True), SFEM()]
