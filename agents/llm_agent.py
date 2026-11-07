"""A subject played by a language model: renderer -> backend -> parser, one attempt per call."""

from __future__ import annotations

from dataclasses import replace

from llm.base import Backend, Messages, Sampling
from prompting.parser import ParseError, parse_reply
from prompting.renderer import render_round
from prompting.templates import PromptSet

from .base import Agent, CallRecord, Decision, InvalidReply, Observation


class LLMAgent(Agent):
    def __init__(self, backend: Backend, prompts: PromptSet, sampling: Sampling | None = None):
        self.backend = backend
        self.prompts = prompts
        self.sampling = sampling or backend.default_sampling
        self.name = backend.name

    def _call(self, messages: Messages, seed: int | None) -> CallRecord:
        sampling = replace(self.sampling, seed=seed) if seed is not None else self.sampling
        return CallRecord(messages, self.backend.complete(messages, sampling))

    def decide(self, observation: Observation) -> Decision:
        messages = render_round(self.prompts, observation.state, observation.payoffs)
        call = self._call(messages, observation.seed)
        try:
            parsed = parse_reply(call.completion.text, self.prompts.move_labels)
        except ParseError as e:
            raise InvalidReply(str(e), call) from e
        return Decision(
            move=parsed.move,
            reasoning=parsed.reasoning,
            thinking=call.completion.reasoning,
            raw_text=call.completion.text,
            call=call,
        )

    def ask(self, messages: Messages, seed: int | None = None) -> CallRecord:
        return self._call(messages, seed)
