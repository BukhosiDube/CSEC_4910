"""Every text to label: rounds 2..T of every completed game, the <reasoning> block and the hidden
thinking separately. Only finished games count (summary.json exists); incomplete/ is never read."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path

TEXT_FIELDS = {"reasoning": "subject_reasoning_text", "thinking": "subject_thinking_text"}
DEFAULT_EXPERIMENTS = ("main_api", "stag_hunt_api", "matching_pennies_v2_api")


@dataclass(frozen=True)
class Item:
    item_id: str           # "<game_id>:<round>:<text_type>": the join key back to the rounds
    game_id: str
    experiment: str
    phase: str
    subject_model: str
    condition: str
    trial: int
    round_number: int
    game_phase: str
    text_type: str         # "reasoning" | "thinking"
    text: str

    def record_fields(self) -> dict:
        """What is stored next to the label. Never sent to the classifier."""
        d = dict(self.__dict__)
        d.pop("text")
        d["text_chars"] = len(self.text)
        return d


def collect(data_root: Path, experiments=DEFAULT_EXPERIMENTS) -> list[Item]:
    items = []
    for exp in experiments:
        for summary in sorted(Path(data_root, exp).glob("phase*/*/*/trial_*.summary.json")):
            rounds = summary.with_name(summary.name.replace(".summary.json", ".rounds.jsonl"))
            for line in rounds.read_text(encoding="utf-8").splitlines():
                r = json.loads(line)
                if r["round_number"] < 2:          # no history to respond to yet
                    continue
                for text_type, field in TEXT_FIELDS.items():
                    items.append(Item(
                        f"{r['game_id']}:{r['round_number']}:{text_type}", r["game_id"], r["experiment"],
                        r["phase"], r["subject_model"], r["condition"], r["trial"], r["round_number"],
                        r["game_phase"], text_type, r.get(field) or ""))
    return items


def in_random_order(items: list[Item], seed: int = 4910) -> list[Item]:
    """A fixed shuffle, so the first N labelled are a random sample (used for the cost estimate)."""
    out = sorted(items, key=lambda i: i.item_id)
    random.Random(seed).shuffle(out)
    return out
