"""Three-player experiments: GroupSpec (one game, as plain values) and YAML -> list[GroupSpec].

Conditions:
  TRIO        the three LLMs together; the seat order cycles through all 6 orders by trial
  AC, AD, TFT, GRIM, TFT_AD (any group strategy or X_Y switch)
              two LLMs plus a scripted player. By trial (k = trial - 1): the LLM pair cycles through
              the 3 pairs (k % 3), the scripted seat through the 3 positions ((k // 3) % 3), and the
              pair's order flips after 9 trials ((k // 9) % 2): trials 1-18 cover all 18 arrangements.
As for GameSpec, game_id is a hash of the spec and seeds derive from it.
"""

from __future__ import annotations

import hashlib
import itertools
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import yaml

from game.group import GroupPayoff, GroupSchedule
from llm.registry import DEFAULT_MODELS_FILE, load_model_configs
from prompting.checks import check_rounds

TRIO = "TRIO"
SCRIPTED = "scripted:"
_REQUIRED = ("name", "prompt_version", "num_rounds", "switch_after", "payoffs", "max_retries", "checks",
             "llms", "trials", "conditions")


@dataclass(frozen=True)
class GroupSpec:
    experiment: str
    condition: str
    trial: int
    seats: tuple[str, ...]              # model key, or "scripted:<condition>"
    num_rounds: int
    switch_after: int | None            # None unless the scripted seat switches
    cooperate: tuple[float, ...]        # payoff table, by number of other cooperators
    defect: tuple[float, ...]
    prompt_version: str
    temperature: float
    max_tokens: int | None
    max_retries: int
    check_rounds: tuple[int, ...]

    def to_dict(self) -> dict:
        d = asdict(self)
        for k in ("seats", "cooperate", "defect", "check_rounds"):
            d[k] = list(d[k])
        return d

    @property
    def game_id(self) -> str:
        return hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:16]

    @property
    def seed(self) -> int:
        return int(self.game_id[:8], 16) >> 1

    @property
    def payoff(self) -> GroupPayoff:
        return GroupPayoff(self.cooperate, self.defect)

    @property
    def llm_models(self) -> list[str]:
        return [s for s in self.seats if not s.startswith(SCRIPTED)]


def seat_order(condition: str, trial: int, llms: list[str]) -> tuple[str, ...]:
    k = trial - 1
    if condition == TRIO:
        perms = list(itertools.permutations(llms))
        return perms[k % len(perms)]
    pairs = list(itertools.combinations(llms, 2))
    pair = list(pairs[k % len(pairs)])
    if (k // 9) % 2:
        pair.reverse()
    pair.insert((k // len(pairs)) % 3, SCRIPTED + condition)
    return tuple(pair)


def load_group_plan(path: Path, models_file: Path = DEFAULT_MODELS_FILE) -> list[GroupSpec]:
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    missing = [k for k in _REQUIRED if k not in cfg]
    if missing:
        raise ValueError(f"{path}: missing keys {missing}")
    models = load_model_configs(models_file)
    llms = list(cfg["llms"])
    if len(llms) != 3 or len(set(llms)) != 3:
        raise ValueError(f"{path}: llms must name 3 different models")
    for m in llms:
        if m not in models:
            raise ValueError(f"{path}: {m!r} is not in {models_file}")
    sampling = [models[m].get("sampling") or {} for m in llms]
    if len({(s.get("temperature"), s.get("max_tokens")) for s in sampling}) != 1:
        raise ValueError(f"{path}: the three models must share temperature and max_tokens")
    temperature = (cfg.get("sampling") or {}).get("temperature", sampling[0].get("temperature", 1.0))
    payoff = GroupPayoff(tuple(cfg["payoffs"]["cooperate"]), tuple(cfg["payoffs"]["defect"]))
    if payoff.num_players != 3 or not payoff.is_social_dilemma():
        raise ValueError(f"{path}: payoffs must be a three-player social dilemma")
    n = cfg["num_rounds"]
    checks = check_rounds(n, every=cfg["checks"]["every"], extra=cfg["checks"].get("extra_rounds", []))
    specs = []
    for cond in cfg["conditions"]:
        switch_after = cfg["switch_after"] if "_" in cond else None
        if cond != TRIO:
            GroupSchedule.from_condition(cond, switch_after)               # validates the name
        for trial in range(1, cfg["trials"] + 1):
            specs.append(GroupSpec(
                experiment=cfg["name"], condition=cond, trial=trial, seats=seat_order(cond, trial, llms),
                num_rounds=n, switch_after=switch_after, cooperate=payoff.cooperate, defect=payoff.defect,
                prompt_version=cfg["prompt_version"], temperature=temperature,
                max_tokens=sampling[0].get("max_tokens"), max_retries=cfg["max_retries"], check_rounds=checks))
    return specs
