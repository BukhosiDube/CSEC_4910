"""Agent interface.

An agent makes ONE attempt per decide() call. If an LLM's reply can't be
parsed it raises InvalidReply; whether to re-ask or abort is the harness's job.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from game.payoffs import PayoffMatrix
from game.types import GameState, Move
from llm.base import Completion, Messages


@dataclass(frozen=True)
class Observation:
    """What the subject is shown before choosing a move. Never includes the
    opponent's move for the current round (simultaneous play)."""
    state: GameState           # completed rounds only, from the subject's point of view
    payoffs: PayoffMatrix
    seed: int | None = None    # sampling seed for this attempt

    @property
    def round_number(self) -> int:
        return self.state.next_round


@dataclass(frozen=True)
class CallRecord:
    """One request to a model and what came back."""
    messages: Messages
    completion: Completion


@dataclass(frozen=True)
class Decision:
    move: Move
    reasoning: str | None = None   # text of the <reasoning> block
    thinking: str | None = None    # separate hidden thinking returned by the server
    raw_text: str | None = None
    call: CallRecord | None = None


class InvalidReply(Exception):
    """The model replied, but no valid move could be parsed."""

    def __init__(self, message: str, call: CallRecord):
        super().__init__(message)
        self.call = call


class Agent(ABC):
    name: str

    @abstractmethod
    def decide(self, observation: Observation) -> Decision:
        ...

    def ask(self, messages: Messages, seed: int | None = None) -> CallRecord | None:
        """Answer a side question (comprehension check). None = this agent can't."""
        return None
