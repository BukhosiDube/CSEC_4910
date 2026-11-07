"""Model reply text -> Move.

Rules (agreed with the student):
- Ignore anything inside <think>...</think> or <reasoning>...</reasoning>, so a
  model that writes out the answer format while thinking isn't misread.
- Use the LAST remaining <move>...</move> tag. Case and surrounding whitespace
  or markdown decoration (* ` " ' .) don't matter.
- The word inside must be one of the game's move labels (COOPERATE or DEFECT unless the
  prompt set says otherwise). Anything else is a ParseError; we never guess a move.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from game.types import Move


class ParseError(ValueError):
    pass


@dataclass(frozen=True)
class ParsedReply:
    move: Move
    reasoning: str | None  # text of the first <reasoning> block, if any


_THINK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_REASONING = re.compile(r"<reasoning>(.*?)</reasoning>", re.DOTALL | re.IGNORECASE)
_MOVE = re.compile(r"<move>(.*?)</move>", re.DOTALL | re.IGNORECASE)
_DECORATION = " \t\r\n*`\"'."


def strip_thinking(text: str) -> str:
    """Remove <think> blocks. Some servers drop the opening tag and send only
    "...</think>", so everything before a stray closing tag is thinking too."""
    text = _THINK.sub("", text)
    if re.search(r"</think>", text, re.IGNORECASE):
        text = re.split(r"</think>", text, flags=re.IGNORECASE)[-1]
    return text


def parse_reply(text: str, labels: dict[str, str] | None = None) -> ParsedReply:
    visible = strip_thinking(text)
    reasoning_match = _REASONING.search(visible)
    reasoning = reasoning_match.group(1).strip() if reasoning_match else None
    outside_reasoning = _REASONING.sub("", visible)

    tags = _MOVE.findall(outside_reasoning)
    if not tags:
        raise ParseError("no <move> tag found outside reasoning")
    word = tags[-1].strip(_DECORATION).upper()
    moves = {shown.upper(): Move(name) for name, shown in (labels or {m.value: m.value for m in Move}).items()}
    if word not in moves:
        raise ParseError(f"<move> contains {tags[-1]!r}, not {' or '.join(moves)}")
    return ParsedReply(move=moves[word], reasoning=reasoning)
