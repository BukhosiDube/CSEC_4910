"""The Method 7 folds on the main study: which games GLM builds from and which it must predict.

Per subject model and per version (moves / reasoning), 17 folds:
  loco_<C>          leave one condition out: build from the other 13 conditions, predict condition C (x14)
  fixed_to_switch   build from the 8 fixed-opponent conditions, predict the 6 switch conditions
  trials_A, trials_B  per condition a seeded random half of the trials builds and the other half is
                    predicted; B swaps the halves, so every game is predicted once
-> 2 models x 2 versions x 17 = 68 GLM calls.

Reasoning version: GLM sees the moves of every build game plus the <reasoning> text of every round of
2 build games per condition (student decision 2026-11-24), chosen by a seed fixed per model and
condition, so the same games are shown in every fold where they are available.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from evaluation.games import FIXED_CONDITIONS, MAIN_CONDITIONS, SWITCH_CONDITIONS, EvalGame

VERSIONS = ("moves", "reasoning")
REASONING_GAMES_PER_CONDITION = 2
TRIAL_SPLIT_SEED = 4910


@dataclass(frozen=True)
class Fold:
    model: str
    version: str
    name: str
    build: tuple[EvalGame, ...]
    test: tuple[EvalGame, ...]
    reasoning_games: frozenset[str]

    @property
    def fold_id(self) -> str:
        return f"{self.model}/{self.version}/{self.name}"


def trial_halves(games: list[EvalGame], seed: int = TRIAL_SPLIT_SEED) -> tuple[list[EvalGame], list[EvalGame]]:
    """Per condition, a seeded random half of the trials (A) and the rest (B)."""
    a, b = [], []
    for cond in sorted({g.condition for g in games}):
        gs = sorted((g for g in games if g.condition == cond), key=lambda g: g.trial)
        picked = set(random.Random(f"{seed}:{cond}").sample([g.trial for g in gs], len(gs) // 2))
        for g in gs:
            (a if g.trial in picked else b).append(g)
    return a, b


def reasoning_choice(model: str, build: list[EvalGame]) -> frozenset[str]:
    chosen = set()
    for cond in sorted({g.condition for g in build}):
        gs = sorted((g for g in build if g.condition == cond), key=lambda g: g.trial)
        rng = random.Random(f"evaluator-reasoning:{model}:{cond}")
        trials = rng.sample([g.trial for g in sorted(gs, key=lambda g: g.trial)],
                            min(REASONING_GAMES_PER_CONDITION, len(gs)))
        chosen |= {g.game_id for g in gs if g.trial in trials}
    return frozenset(chosen)


def main_folds(games: list[EvalGame], models: list[str] | None = None,
               versions: tuple[str, ...] = VERSIONS) -> list[Fold]:
    out = []
    for model in models or sorted({g.subject for g in games}):
        mine = [g for g in games if g.subject == model]
        if {g.condition for g in mine} != set(MAIN_CONDITIONS):
            raise ValueError(f"{model}: expected the 14 main conditions, found {sorted({g.condition for g in mine})}")
        splits = [(f"loco_{c}", [g for g in mine if g.condition != c], [g for g in mine if g.condition == c])
                  for c in MAIN_CONDITIONS]
        splits.append(("fixed_to_switch", [g for g in mine if g.condition in FIXED_CONDITIONS],
                       [g for g in mine if g.condition in SWITCH_CONDITIONS]))
        a, b = trial_halves(mine)
        splits += [("trials_A", a, b), ("trials_B", b, a)]
        for version in versions:
            for name, build, test in splits:
                rg = reasoning_choice(model, build) if version == "reasoning" else frozenset()
                out.append(Fold(model, version, name, tuple(build), tuple(test), rg))
    return out
