"""config/models.yaml -> Backend.

A model entry gives either a fixed base_url (hosted APIs) or an endpoint_file
(cluster models). The endpoint file is written by the Slurm job once vLLM is
healthy — it is the only link between serving/ and Python.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

from .base import Backend, Sampling
from .openai_compat import OpenAICompatBackend

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODELS_FILE = PROJECT_ROOT / "config" / "models.yaml"

_ALLOWED_KEYS = {
    "model", "base_url", "endpoint_file", "api_key_env", "capabilities",
    "sampling", "extra_body", "timeout_s", "max_attempts", "notes",
}


def load_model_configs(path: Path = DEFAULT_MODELS_FILE) -> dict[str, dict[str, Any]]:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    models = data.get("models") or {}
    for name, cfg in models.items():
        unknown = set(cfg) - _ALLOWED_KEYS
        if unknown:
            raise ValueError(f"{path}: model {name!r} has unknown keys {sorted(unknown)}")
        if ("base_url" in cfg) == ("endpoint_file" in cfg):
            raise ValueError(f"{path}: model {name!r} needs exactly one of base_url / endpoint_file")
        if "model" not in cfg:
            raise ValueError(f"{path}: model {name!r} is missing 'model'")
    return models


def resolve_base_url(name: str, cfg: dict[str, Any], root: Path = PROJECT_ROOT) -> str:
    if "base_url" in cfg:
        return cfg["base_url"]
    endpoint = root / cfg["endpoint_file"]
    if not endpoint.exists():
        raise FileNotFoundError(
            f"model {name!r}: endpoint file {endpoint} not found. "
            "It is written by the Slurm serving job once vLLM is healthy — is the job running?")
    return json.loads(endpoint.read_text(encoding="utf-8"))["base_url"]


def build_backend(name: str, models_file: Path = DEFAULT_MODELS_FILE,
                  root: Path = PROJECT_ROOT) -> Backend:
    configs = load_model_configs(models_file)
    if name not in configs:
        raise KeyError(f"unknown model {name!r}; known: {sorted(configs)}")
    cfg = configs[name]
    optional = {k: cfg[k] for k in ("timeout_s", "max_attempts") if k in cfg}
    return OpenAICompatBackend(
        name=name,
        base_url=resolve_base_url(name, cfg, root),
        model=cfg["model"],
        api_key_env=cfg.get("api_key_env"),
        capabilities=frozenset(cfg.get("capabilities") or ()),
        default_sampling=Sampling(**(cfg.get("sampling") or {})),
        extra_body=cfg.get("extra_body"),
        **optional,
    )
