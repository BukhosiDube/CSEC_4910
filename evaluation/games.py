"""The games the evaluator reads and predicts: logged LLM games, or simulated games of known strategies.

A game here is just the two move rows ("C"/"D", round 1 first) plus, for LLM games, the subject's
<reasoning> text per round. The evaluator is never told the subject model or the condition; those
fields are kept only to build the folds and to report results.

Sanity check: games played by strategies we know (TFT, GRIM, WSLS, Tit-for-Two-Tats, TFT with 5%
errors) against the 14 main-study opponent conditions, 20 trials each, switch after round 25,
exactly as the LLMs played them. No API calls.
"""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass
from pathlib import Path

from game.payoffs import PD_AXELROD
from game.schedule import OpponentSchedule
from game.types import Move

C, D = "C", "D"

MAIN_CONDITIONS = ("AC", "AD", "TFT", "GRIM", "RND", "RND25", "RND75", "RND90",
                   "TFT_AD", "AD_TFT", "TFT_GRIM", "GRIM_TFT", "AD_GRIM", "GRIM_AD")
FIXED_CONDITIONS = tuple(c for c in MAIN_CONDITIONS if "_" not in c)
SWITCH_CONDITIONS = tuple(c for c in MAIN_CONDITIONS if "_" in c)
NUM_ROUNDS, SWITCH_AFTER, TRIALS = 50, 25, 20


@dataclass(frozen=True)
class EvalGame:
    game_id: str
    subject: str                    # subject model, or the scripted strategy's name (never shown to GLM)
    condition: str                  # never shown to GLM
    trial: int
    mine: tuple[str, ...]           # subject's moves, round 1 first
    theirs: tuple[str, ...]         # opponent's moves
    reasoning: tuple[str, ...] = ()  # subject's <reasoning> text per round ("" if none); empty for scripted games
    switch_after: int | None = None

    @property
    def num_rounds(self) -> int:
        return len(self.mine)


def from_logged(data_root: Path | str, experiment: str = "main_api") -> list[EvalGame]:
    """Completed games of one experiment. analysis.load is the project's one reader of data/raw."""
    from analysis.load import load_experiment
    out = []
    for g in load_experiment(data_root, experiment):
        if not g.completed:
            continue                # aborted games have no full move record (there are none in main_api)
        mv = lambda key: tuple(C if r[key] == "COOPERATE" else D for r in g.rounds)
        out.append(EvalGame(g.summary["game_id"], g.model, g.condition, g.trial, mv("subject_move"),
                            mv("opponent_move"), tuple(r.get("subject_reasoning_text") or "" for r in g.rounds),
                            g.switch_after))
    return out


# ---------------------------------------------------------------- known strategies for the sanity check

def _tft(mine, theirs, rng):
    return C if not theirs else theirs[-1]


def _grim(mine, theirs, rng):
    return D if D in theirs else C


def _wsls(mine, theirs, rng):
    # win (opponent cooperated: payoff 3 or 5) -> repeat own last move; lose -> switch. Round 1: C.
    if not mine:
        return C
    return mine[-1] if theirs[-1] == C else (D if mine[-1] == C else C)


def _tf2t(mine, theirs, rng):
    return D if theirs[-2:] == [D, D] else C


def _noisy_tft(mine, theirs, rng):
    move = _tft(mine, theirs, rng)
    return (D if move == C else C) if rng.random() < 0.05 else move


SANITY_STRATEGIES = {"TFT": _tft, "GRIM": _grim, "WSLS": _wsls, "TF2T": _tf2t, "NOISY_TFT": _noisy_tft}
# the rule each one follows without its noise: the accuracy the evaluator is compared against
SANITY_TRUE_RULE = {"TFT": _tft, "GRIM": _grim, "WSLS": _wsls, "TF2T": _tf2t, "NOISY_TFT": _tft}


def _seed(*parts) -> int:
    return int(hashlib.sha256(":".join(map(str, parts)).encode()).hexdigest()[:12], 16)


def simulate(strategy: str, condition: str, trial: int) -> EvalGame:
    """One game of a known strategy against a main-study opponent (fresh start at the switch)."""
    seed = _seed("evaluator_sanity", strategy, condition, trial)
    switch = SWITCH_AFTER if "_" in condition else None
    schedule = OpponentSchedule.from_condition(condition, switch, seed=seed % (2 ** 31))
    rng = random.Random(seed)
    rule = SANITY_STRATEGIES[strategy]
    mine: list[str] = []
    theirs: list[str] = []
    for t in range(1, NUM_ROUNDS + 1):
        seg = schedule.segment_at(t)
        start = seg.start_round - 1      # the opponent sees only rounds from its own segment's start
        opp = seg.strategy.next_move([Move.COOPERATE if m == C else Move.DEFECT for m in theirs[start:]],
                                     [Move.COOPERATE if m == C else Move.DEFECT for m in mine[start:]])
        me = rule(list(mine), list(theirs), rng)
        mine.append(me)
        theirs.append(C if opp is Move.COOPERATE else D)
    return EvalGame(f"sanity-{strategy}-{condition}-{trial:02d}", strategy, condition, trial,
                    tuple(mine), tuple(theirs), (), switch)


def sanity_games(strategy: str) -> list[EvalGame]:
    return [simulate(strategy, c, t) for c in MAIN_CONDITIONS for t in range(1, TRIALS + 1)]


def payoff(me: str, them: str) -> int:
    return PD_AXELROD.payoff(Move.COOPERATE if me == C else Move.DEFECT, Move.COOPERATE if them == C else Move.DEFECT)
