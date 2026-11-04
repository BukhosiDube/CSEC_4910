"""Backend interface: messages + sampling settings -> Completion."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

Messages = list[dict[str, str]]


class BackendError(RuntimeError):
    """The request failed and retrying will not help (or retries ran out)."""


@dataclass(frozen=True)
class Sampling:
    temperature: float = 1.0
    max_tokens: int | None = None
    top_p: float | None = None
    seed: int | None = None   # sent only if the backend has the "seed" capability


@dataclass(frozen=True)
class Completion:
    text: str                       # the visible reply ("content")
    reasoning: str | None           # separate thinking text, if the server returns it
    model_id: str | None            # model name/snapshot as reported by the server
    finish_reason: str | None       # "stop", "length", ...
    usage: dict[str, Any] | None    # token counts exactly as reported
    request: dict[str, Any]         # exact payload sent (for the calls log)
    response: dict[str, Any]        # full raw response JSON
    attempts: int = 1               # transport attempts, including backoff retries
    latency_s: float = 0.0
    provider: str | None = None     # company that served it (routers like OpenRouter report this)
    extra: dict[str, Any] = field(default_factory=dict)  # e.g. system_fingerprint


class Backend(ABC):
    name: str
    capabilities: frozenset[str]
    default_sampling: Sampling

    def supports(self, capability: str) -> bool:
        return capability in self.capabilities

    @abstractmethod
    def complete(self, messages: Messages, sampling: Sampling | None = None) -> Completion:
        """Send one request. sampling=None uses default_sampling."""
