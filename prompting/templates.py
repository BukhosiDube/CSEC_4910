"""Load a versioned prompt set from config/prompts/<version>/prompts.yaml."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

from game.types import Move

DEFAULT_PROMPTS_DIR = Path(__file__).resolve().parent.parent / "config" / "prompts"

_REQUIRED = (
    "version", "system", "round_header", "history_line", "history_empty",
    "move_instructions", "check_intro", "check_format", "answer_hints", "questions",
)


@dataclass(frozen=True)
class PromptSet:
    version: str
    system: str
    round_header: str
    history_line: str
    history_empty: str
    move_instructions: str
    check_intro: str
    check_format: str
    answer_hints: dict[str, str]
    questions: dict[str, str]
    # What the subject sees for each internal move; logs always hold the internal names.
    move_labels: dict[str, str] = field(default_factory=lambda: {m.value: m.value for m in Move})

    def label(self, move: Move) -> str:
        return self.move_labels[move.value]


def load_prompts(version: str, prompts_dir: Path = DEFAULT_PROMPTS_DIR) -> PromptSet:
    path = Path(prompts_dir) / version / "prompts.yaml"
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    missing = [k for k in _REQUIRED if k not in data]
    if missing:
        raise ValueError(f"{path}: missing keys {missing}")
    if data["version"] != version:
        raise ValueError(f"{path}: declares version {data['version']!r}, expected {version!r}")
    optional = {"move_labels": data["move_labels"]} if "move_labels" in data else {}
    return PromptSet(**{k: data[k] for k in _REQUIRED}, **optional)
