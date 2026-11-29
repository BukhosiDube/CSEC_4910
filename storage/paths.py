"""Where each game's files live, and the complete/incomplete rules.

A game is complete if and only if its summary.json exists. Partial files from
an interrupted run are moved to incomplete/ (kept for audit), never resumed.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path


@dataclass(frozen=True)
class GamePaths:
    directory: Path
    stem: str            # e.g. "trial_03"

    def _file(self, suffix: str) -> Path:
        return self.directory / f"{self.stem}.{suffix}"

    @property
    def rounds(self) -> Path:
        return self._file("rounds.jsonl")

    @property
    def calls(self) -> Path:
        return self._file("calls.jsonl")

    @property
    def transcript(self) -> Path:
        return self._file("transcript.txt")

    @property
    def summary(self) -> Path:
        return self._file("summary.json")

    def partial_files(self) -> list[Path]:
        return [p for p in (self.rounds, self.calls, self.transcript) if p.exists()]


def game_paths(root: Path, experiment: str, phase: str, model: str, condition: str, trial: int) -> GamePaths:
    return GamePaths(Path(root) / experiment / phase / model / condition, f"trial_{trial:02d}")


def is_complete(paths: GamePaths) -> bool:
    return paths.summary.exists()


def completed_game_id(paths: GamePaths) -> str | None:
    if not paths.summary.exists():
        return None
    return json.loads(paths.summary.read_text(encoding="utf-8")).get("game_id")


def quarantine_incomplete(paths: GamePaths) -> list[Path]:
    """Move leftover files of an unfinished game into incomplete/<stem>_<UTC time>/.

    Empty files are deleted instead: a game that stopped before its first reply has
    nothing to audit, and an empty incomplete/ folder only looks like lost data.
    """
    files = []
    for f in paths.partial_files():
        if f.stat().st_size:
            files.append(f)
        else:
            f.unlink()
    if not files:
        return []
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    target = paths.directory / "incomplete" / f"{paths.stem}_{stamp}"
    target.mkdir(parents=True)
    moved = []
    for f in files:
        dest = target / f.name
        f.rename(dest)
        moved.append(dest)
    return moved


def group_game_paths(root: Path, experiment: str, condition: str, trial: int) -> GamePaths:
    """Three-player games: data/raw/<experiment>/<condition>/trial_XX.* (no single subject model)."""
    return GamePaths(Path(root) / experiment / condition, f"trial_{trial:02d}")
