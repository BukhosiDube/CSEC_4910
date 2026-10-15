"""A fake model for tests and dry runs. Replies come from a responder function,
so tests can script anything: fixed text, a sequence, or logic that reads the prompt."""

from __future__ import annotations

from typing import Callable, Iterable

from .base import Backend, Completion, Messages, Sampling

# (messages, sampling, call_index) -> reply text, or (reply text, reasoning text)
Responder = Callable[[Messages, Sampling, int], "str | tuple[str, str | None]"]


class MockBackend(Backend):
    def __init__(self, responder: Responder, *, name: str = "mock",
                 capabilities: Iterable[str] = ("seed",),
                 default_sampling: Sampling = Sampling()):
        self.name = name
        self.capabilities = frozenset(capabilities)
        self.default_sampling = default_sampling
        self._responder = responder
        self.calls: list[tuple[Messages, Sampling]] = []

    def complete(self, messages: Messages, sampling: Sampling | None = None) -> Completion:
        sampling = sampling or self.default_sampling
        index = len(self.calls)
        self.calls.append((messages, sampling))
        out = self._responder(messages, sampling, index)
        text, reasoning = out if isinstance(out, tuple) else (out, None)
        request = {"model": self.name, "messages": messages, "temperature": sampling.temperature}
        return Completion(
            text=text, reasoning=reasoning, model_id=self.name, finish_reason="stop",
            usage={"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            request=request, response={"mock": True, "content": text},
        )


def fixed(text: str) -> Responder:
    return lambda messages, sampling, i: text


def sequence(texts: list[str]) -> Responder:
    """Reply with texts in order; the last one repeats once the list runs out."""
    return lambda messages, sampling, i: texts[min(i, len(texts) - 1)]
