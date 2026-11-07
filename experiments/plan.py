"""Experiment YAML -> list of GameSpecs (one per model x phase x condition x trial)."""

from __future__ import annotations

from pathlib import Path

import yaml

from game.schedule import OpponentSchedule
from llm.registry import DEFAULT_MODELS_FILE, load_model_configs
from prompting.checks import check_rounds

from .spec import GameSpec

_REQUIRED = ("name", "prompt_version", "num_rounds", "switch_after", "payoffs",
             "max_retries", "checks", "subjects", "trials", "phases")


def load_plan(path: Path, models_file: Path = DEFAULT_MODELS_FILE) -> list[GameSpec]:
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    missing = [k for k in _REQUIRED if k not in cfg]
    if missing:
        raise ValueError(f"{path}: missing keys {missing}")
    models = load_model_configs(models_file)

    p = cfg["payoffs"]
    payoffs = (p["reward"], p["sucker"], p["temptation"], p["punishment"])
    n = cfg["num_rounds"]
    checks = check_rounds(n, every=cfg["checks"]["every"], extra=cfg["checks"].get("extra_rounds", []))
    sampling = cfg.get("sampling") or {}

    specs = []
    for model in cfg["subjects"]:
        if model not in models:
            raise ValueError(f"{path}: subject {model!r} is not in {models_file}")
        model_sampling = models[model].get("sampling") or {}
        temperature = sampling.get("temperature", model_sampling.get("temperature", 1.0))
        max_tokens = sampling.get("max_tokens", model_sampling.get("max_tokens"))
        for phase, conditions in cfg["phases"].items():
            if phase not in ("phase0", "phase1"):
                raise ValueError(f"{path}: unknown phase {phase!r}")
            for condition in conditions:
                is_switch = "_" in condition
                if is_switch != (phase == "phase1"):
                    raise ValueError(f"{path}: condition {condition!r} doesn't belong in {phase}")
                switch_after = cfg["switch_after"] if is_switch else None
                OpponentSchedule.from_condition(condition, switch_after=switch_after)  # validates names
                for trial in range(1, cfg["trials"] + 1):
                    specs.append(GameSpec(
                        experiment=cfg["name"], phase=phase, model=model, condition=condition,
                        trial=trial, num_rounds=n, switch_after=switch_after, payoffs=payoffs,
                        prompt_version=cfg["prompt_version"], temperature=temperature,
                        max_tokens=max_tokens, max_retries=cfg["max_retries"], check_rounds=checks,
                        zero_sum=bool(p.get("zero_sum", False)),
                    ))
    return specs
