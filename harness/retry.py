"""Re-ask policy for unparseable replies: re-send the identical messages (a fresh
sample with a new seed, no "please reformat" text), up to max_retries times,
then abort the game. Never invent a move."""

from __future__ import annotations

from typing import Callable

from agents.base import Decision, InvalidReply


class AbortGame(Exception):
    def __init__(self, reason: str, detail: str):
        super().__init__(f"{reason}: {detail}")
        self.reason = reason
        self.detail = detail


def decide_with_retries(
    attempt_fn: Callable[[int], Decision],
    max_retries: int,
    on_invalid: Callable[[int, InvalidReply], None],
) -> tuple[Decision, int]:
    """Call attempt_fn(attempt) for attempt = 1 .. 1 + max_retries.

    Returns (decision, attempts used). Calls on_invalid for each failed attempt.
    Raises AbortGame if every attempt fails.
    """
    last: InvalidReply | None = None
    for attempt in range(1, max_retries + 2):
        try:
            return attempt_fn(attempt), attempt
        except InvalidReply as e:
            on_invalid(attempt, e)
            last = e
    raise AbortGame("invalid_output", f"{max_retries + 1} unparseable replies; last: {last}")
