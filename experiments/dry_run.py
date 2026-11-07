"""Fake-model responder for --mock runs: exercises the whole pipeline locally.
Mostly copies the opponent's last move, sometimes deviates, and occasionally
replies without a move tag so re-asks show up in the logs."""

from __future__ import annotations

import random
import re

from llm.base import Messages, Sampling


def dry_run_responder(messages: Messages, sampling: Sampling, call_index: int):
    rng = random.Random(sampling.seed)
    text = messages[-1]["content"]
    if "Before you choose your move" in text:
        n = len(re.findall(r"<a\d+>", text))
        return "".join(f"<a{i}>{rng.choice(['3', '5', 'COOPERATE'])}</a{i}>" for i in range(1, n + 1))
    first, second = ("A", "B") if "<move>A</move>" in text else ("COOPERATE", "DEFECT")
    if rng.random() < 0.03:
        return "Let me think about this carefully... I'll cooperate."     # no tag -> re-ask
    last = re.findall(rf"opponent played ({first}|{second})", text)
    move = last[-1] if last else first
    if rng.random() < 0.1:
        move = second if move == first else first
    return (f"<reasoning>(mock) The other player last played {last[-1] if last else 'nothing yet'}; "
            f"I'll play {move}.</reasoning>\n<move>{move}</move>")
