"""An LLM player in a three-player game: group renderer -> backend -> parser, one attempt per call.
Same contract as LLMAgent: an unparseable reply raises InvalidReply; re-asking is the harness's job."""

from __future__ import annotations

from dataclasses import replace

from game.group import GroupPayoff, GroupState
from llm.base import Backend, Messages, Sampling
from prompting.group import GroupPromptSet, render_group_round
from prompting.parser import ParseError, parse_reply

from .base import CallRecord, Decision, InvalidReply


class GroupLLMAgent:
    def __init__(self, backend: Backend, prompts: GroupPromptSet, sampling: Sampling | None = None):
        self.backend = backend
        self.prompts = prompts
        self.sampling = sampling or backend.default_sampling
        self.name = backend.name

    def _call(self, messages: Messages, seed: int | None) -> CallRecord:
        sampling = replace(self.sampling, seed=seed) if seed is not None else self.sampling
        return CallRecord(messages, self.backend.complete(messages, sampling))

    def decide(self, state: GroupState, payoff: GroupPayoff, seat: int, seed: int | None = None) -> Decision:
        """Move for state.next_round from `seat`'s point of view. The state holds completed rounds only,
        so no player ever sees another's move for the current round."""
        call = self._call(render_group_round(self.prompts, state, payoff, seat), seed)
        try:
            parsed = parse_reply(call.completion.text)
        except ParseError as e:
            raise InvalidReply(str(e), call) from e
        return Decision(parsed.move, parsed.reasoning, call.completion.reasoning, call.completion.text, call)

    def ask(self, messages: Messages, seed: int | None = None) -> CallRecord:
        return self._call(messages, seed)
