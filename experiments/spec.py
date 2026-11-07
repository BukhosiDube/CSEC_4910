"""GameSpec: everything that defines one game, as plain values.

game_id is a hash of the spec, so the same settings always give the same id,
and the game's seed is derived from the id. Change any setting and you get a
different game_id (and different seeds).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class GameSpec:
    experiment: str
    phase: str                          # "phase0" | "phase1"
    model: str                          # name in config/models.yaml
    condition: str                      # "TFT" or "TFT_AD" etc.
    trial: int                          # 1-based
    num_rounds: int
    switch_after: int | None            # None for phase0
    payoffs: tuple[int, int, int, int]  # (reward, sucker, temptation, punishment)
    prompt_version: str
    temperature: float
    max_tokens: int | None
    max_retries: int
    check_rounds: tuple[int, ...]
    zero_sum: bool = False              # the opponent gets minus the subject's payoff

    def to_dict(self) -> dict:
        d = asdict(self)
        if not self.zero_sum:
            del d["zero_sum"]                # so games logged before this field keep their game_id
        d["payoffs"] = list(self.payoffs)
        d["check_rounds"] = list(self.check_rounds)
        return d

    @property
    def game_id(self) -> str:
        canonical = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode()).hexdigest()[:16]

    @property
    def seed(self) -> int:
        return int(self.game_id[:8], 16) >> 1
