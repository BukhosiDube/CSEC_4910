"""One backend for every OpenAI-compatible server (vLLM, OpenRouter, DeepSeek, Alibaba, Z.ai).

Transport-level retries only: rate limits (429), server errors (5xx) and network
failures are retried with exponential backoff. A reply that arrives but has no
valid move is NOT handled here — that's the harness's re-ask policy.
"""

from __future__ import annotations

import http.client
import json
import os
import random
import socket
import ssl
import time
import urllib.error
import urllib.request
from typing import Any, Callable

from .base import Backend, BackendError, Completion, Messages, Sampling

RETRYABLE_STATUS = {408, 409, 429, 500, 502, 503, 504}


class OpenAICompatBackend(Backend):
    def __init__(
        self,
        name: str,
        base_url: str,
        model: str,
        *,
        api_key_env: str | None = None,
        capabilities: frozenset[str] | set[str] = frozenset(),
        default_sampling: Sampling = Sampling(),
        extra_body: dict[str, Any] | None = None,
        timeout_s: float = 600.0,
        max_attempts: int = 8,
        backoff_base_s: float = 2.0,
        backoff_max_s: float = 120.0,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self.name = name
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model = model
        self.api_key_env = api_key_env
        self.capabilities = frozenset(capabilities)
        self.default_sampling = default_sampling
        self.extra_body = dict(extra_body or {})
        self.timeout_s = timeout_s
        self.max_attempts = max_attempts
        self.backoff_base_s = backoff_base_s
        self.backoff_max_s = backoff_max_s
        self._sleep = sleep

    # --- request -------------------------------------------------------------

    def build_payload(self, messages: Messages, sampling: Sampling) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": sampling.temperature,
        }
        if sampling.max_tokens is not None:
            payload["max_tokens"] = sampling.max_tokens
        if sampling.top_p is not None:
            payload["top_p"] = sampling.top_p
        if sampling.seed is not None and self.supports("seed"):
            payload["seed"] = sampling.seed
        payload.update(self.extra_body)
        return payload

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key_env:
            key = os.environ.get(self.api_key_env)
            if not key:
                raise BackendError(f"{self.name}: environment variable {self.api_key_env} is not set")
            headers["Authorization"] = f"Bearer {key}"
        return headers

    def complete(self, messages: Messages, sampling: Sampling | None = None) -> Completion:
        sampling = sampling or self.default_sampling
        payload = self.build_payload(messages, sampling)
        body = json.dumps(payload).encode("utf-8")
        headers = self._headers()

        start = time.monotonic()
        for attempt in range(1, self.max_attempts + 1):
            request = urllib.request.Request(self.url, data=body, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(request, timeout=self.timeout_s) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                error, retry_after = _error_in_body(self.name, data), None
                if error is None:
                    return self._to_completion(payload, data, attempt, time.monotonic() - start)
            except urllib.error.HTTPError as e:
                detail = e.read().decode("utf-8", "replace")[:2000]
                if e.code not in RETRYABLE_STATUS:
                    raise BackendError(f"{self.name}: HTTP {e.code}: {detail}") from e
                error, retry_after = f"HTTP {e.code}: {detail}", _retry_after(e)
            except (urllib.error.URLError, http.client.HTTPException, socket.timeout, TimeoutError,
                    ConnectionError, ssl.SSLError, ValueError) as e:   # ValueError: a reply cut off mid-JSON
                # ssl.SSLError: a corrupted packet on the connection (seen 2026-11-26: 'bad record mac')
                error, retry_after = f"{type(e).__name__}: {e}", None
            if attempt < self.max_attempts:
                self._sleep(self._backoff(attempt, retry_after))
        raise BackendError(f"{self.name}: gave up after {self.max_attempts} attempts; last error: {error}")

    def _backoff(self, attempt: int, retry_after: float | None) -> float:
        if retry_after is not None:
            return min(retry_after, self.backoff_max_s)
        delay = min(self.backoff_base_s * 2 ** (attempt - 1), self.backoff_max_s)
        return delay * random.uniform(0.5, 1.0)   # jitter so parallel games don't retry in lockstep

    # --- response ------------------------------------------------------------

    def _to_completion(self, payload, data, attempts, latency) -> Completion:
        try:
            choice = data["choices"][0]
            message = choice["message"]
        except (KeyError, IndexError, TypeError) as e:
            raise BackendError(f"{self.name}: malformed response: {str(data)[:2000]}") from e
        # DeepSeek's API and older vLLM use "reasoning_content"; newer vLLM uses "reasoning".
        reasoning = message.get("reasoning_content") or message.get("reasoning")
        return Completion(
            text=message.get("content") or "",
            reasoning=reasoning,
            model_id=data.get("model"),
            finish_reason=choice.get("finish_reason"),
            usage=data.get("usage"),
            request=payload,
            response=data,
            attempts=attempts,
            latency_s=latency,
            provider=data.get("provider"),
            extra={k: data[k] for k in ("system_fingerprint", "id") if k in data},
        )


def _error_in_body(name: str, data: Any) -> str | None:
    """Routers can answer HTTP 200 and report the failure in the JSON instead. Returns the
    error text to retry on, or raises for errors that retrying cannot fix."""
    if not isinstance(data, dict):
        return None
    choices = data.get("choices") or [{}]
    error = data.get("error") or (choices[0].get("error") if isinstance(choices[0], dict) else None)
    if not error:
        return None
    code = error.get("code") if isinstance(error, dict) else None
    if isinstance(code, int) and 400 <= code < 500 and code not in RETRYABLE_STATUS:
        raise BackendError(f"{name}: error {code} in response: {str(error)[:2000]}")
    return f"error in response: {str(error)[:2000]}"


def _retry_after(e: urllib.error.HTTPError) -> float | None:
    value = e.headers.get("Retry-After") if e.headers else None
    try:
        return float(value) if value is not None else None
    except ValueError:
        return None
