"""Read finished games from data/raw into memory.

Imports only storage.schema (architecture rule: analysis/ never touches game/, harness/ etc.).
A game is finished if and only if its summary.json exists; files under incomplete/ are never read.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from storage.schema import ROUND_FIELDS, SUMMARY_FIELDS

COOPERATE = "COOPERATE"   # shown to the subject as A in Stag Hunt and Matching Pennies


@dataclass(frozen=True)
class Game:
    summary: dict
    rounds: tuple          # round records (dicts with ROUND_FIELDS), ordered by round_number

    @property
    def model(self) -> str:
        return self.summary["subject_model"]

    @property
    def condition(self) -> str:
        return self.summary["condition"]

    @property
    def phase(self) -> str:
        return self.summary["phase"]

    @property
    def trial(self) -> int:
        return self.summary["trial"]

    @property
    def num_rounds(self) -> int:
        return self.summary["spec"]["num_rounds"]

    @property
    def switch_after(self) -> int | None:
        """Last round of the first strategy; None for a fixed opponent."""
        return self.summary["spec"].get("switch_after")

    @property
    def split(self) -> int:
        """Rounds 1..split are the 'first part'. The switch point, or half way for a fixed opponent,
        so fixed-opponent games give a like-for-like (placebo) comparison."""
        return self.switch_after or self.num_rounds // 2

    @property
    def completed(self) -> bool:
        return self.summary["status"] == "completed"

    @property
    def subject_c(self) -> tuple[bool, ...]:
        """True where the subject cooperated (chose A), indexed from round 1 at position 0."""
        return tuple(r["subject_move"] == COOPERATE for r in self.rounds)

    @property
    def opponent_c(self) -> tuple[bool, ...]:
        return tuple(r["opponent_move"] == COOPERATE for r in self.rounds)


class SchemaMismatch(ValueError):
    """A record lacks a field that storage.schema says it must have."""


def _check(record: dict, fields: tuple, where: Path) -> None:
    missing = [f for f in fields if f not in record]
    if missing:
        raise SchemaMismatch(f"{where}: missing {missing}")


def load_game(summary_path: Path) -> Game:
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    _check(summary, SUMMARY_FIELDS, summary_path)
    rounds_path = summary_path.with_name(summary_path.name.replace(".summary.json", ".rounds.jsonl"))
    rounds = []
    if rounds_path.exists():
        for line in rounds_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                record = json.loads(line)
                _check(record, ROUND_FIELDS, rounds_path)
                rounds.append(record)
    rounds.sort(key=lambda r: r["round_number"])
    if [r["round_number"] for r in rounds] != list(range(1, len(rounds) + 1)):
        raise SchemaMismatch(f"{rounds_path}: rounds are not 1..{len(rounds)}")
    game = Game(summary, tuple(rounds))
    if game.completed and len(rounds) != game.num_rounds:
        raise SchemaMismatch(f"{rounds_path}: completed game has {len(rounds)} of {game.num_rounds} rounds")
    return game


def load_experiment(data_root: Path | str, experiment: str) -> list[Game]:
    """Every finished game (completed or aborted) of one experiment, sorted by model, phase, condition, trial."""
    root = Path(data_root) / experiment
    paths = sorted(root.glob("phase*/*/*/trial_*.summary.json"))   # incomplete/ sits one level deeper: excluded
    games = [load_game(p) for p in paths]
    return sorted(games, key=lambda g: (g.model, g.phase, g.condition, g.trial))
