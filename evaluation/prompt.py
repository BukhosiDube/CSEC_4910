"""Build set -> messages for GLM, and GLM's reply -> (description, code)."""

from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass
from pathlib import Path

import yaml

from evaluation.games import EvalGame

PROMPTS_DIR = Path(__file__).resolve().parent.parent / "config" / "prompts"
DEFAULT_VERSION = "evaluator_v1"


class ReplyParseError(ValueError):
    pass


@dataclass(frozen=True)
class EvaluatorPrompt:
    version: str
    system: str
    user: str
    reasoning_section: str

    def messages(self, games: list[EvalGame], reasoning_games: set[str] = frozenset(), seed: int = 0) -> list[dict]:
        """games in a seeded random order, numbered 1..N (so conditions are not grouped);
        reasoning shown for the games whose game_id is in reasoning_games."""
        order = list(games)
        random.Random(seed).shuffle(order)
        blocks, texts = [], []
        for n, g in enumerate(order, 1):
            blocks.append(render_game(n, g))
            if g.game_id in reasoning_games:
                texts.append(render_reasoning(n, g))
        section = self.reasoning_section.replace("{reasoning}", "\n\n".join(texts)) if texts else ""
        user = (self.user.replace("{n_games}", str(len(order))).replace("{games}", "\n\n".join(blocks))
                .replace("{reasoning_section}", section + "\n" if section else ""))
        return [{"role": "system", "content": self.system}, {"role": "user", "content": user}]


def _rows(moves) -> str:
    s = "".join(moves)
    return " ".join(s[i:i + 10] for i in range(0, len(s), 10))


def render_game(n: int, g: EvalGame) -> str:
    return f"Game {n} ({g.num_rounds} rounds)\n  Player:   {_rows(g.mine)}\n  Opponent: {_rows(g.theirs)}"


def render_reasoning(n: int, g: EvalGame) -> str:
    lines = [f"Game {n}, the Player's explanations:"]
    for t, (m, text) in enumerate(zip(g.mine, g.reasoning), 1):
        if text.strip():
            lines.append(f"Round {t} (Player then played {m}): {' '.join(text.split())}")
    return "\n".join(lines)


def load_prompt(version: str = DEFAULT_VERSION) -> EvaluatorPrompt:
    d = yaml.safe_load((PROMPTS_DIR / version / "prompt.yaml").read_text(encoding="utf-8"))
    if d["version"] != version:
        raise ValueError(f"{version}/prompt.yaml says version {d['version']!r}")
    return EvaluatorPrompt(version, d["system"], d["user"], d["reasoning_section"])


def parse_reply(reply: str) -> tuple[str, str]:
    """-> (description, code). Accepts the JSON answer, optionally inside a code fence."""
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", (reply or "").strip())
    try:
        data = json.loads(text)
    except json.JSONDecodeError as e:
        raise ReplyParseError(f"reply is not JSON: {e}") from None
    if not isinstance(data, dict) or not isinstance(data.get("code"), str) or not data["code"].strip():
        raise ReplyParseError("reply has no 'code' field")
    code = re.sub(r"^```(?:python)?\s*|\s*```$", "", data["code"].strip())
    return str(data.get("description", "")).strip(), code
