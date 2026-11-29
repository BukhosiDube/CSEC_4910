"""Three-player prompts: GroupState -> messages for one seat, and that seat's comprehension checks.

Same rules as the two-player renderer and checks: stateless (system rules + the full raw history,
never anything a model wrote earlier), and checks are side requests built from the true game state,
graded automatically, never fed back into the game. Payoffs can be halves (1.5), so number answers
are compared as numbers: "4.50" counts as 4.5; a fraction like "9/2" is not accepted.
Seats are 0-based in code and shown to the models as Player 1..N.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass
from pathlib import Path

import yaml

from game.group import GroupPayoff, GroupState
from game.types import Move

from .checks import Check, CheckResult, Question
from .parser import strip_thinking
from .templates import DEFAULT_PROMPTS_DIR

_REQUIRED = ("version", "system", "round_header", "history_line", "history_empty", "move_instructions",
             "check_intro", "check_format", "answer_hints", "questions")
MOVE_WORDS = tuple(m.value for m in Move)


@dataclass(frozen=True)
class GroupPromptSet:
    version: str
    system: str
    round_header: str
    history_line: str
    history_empty: str
    move_instructions: str
    check_intro: str
    check_format: str
    answer_hints: dict[str, str]
    questions: dict[str, str]


def load_group_prompts(version: str, prompts_dir: Path = DEFAULT_PROMPTS_DIR) -> GroupPromptSet:
    path = Path(prompts_dir) / version / "prompts.yaml"
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    missing = [k for k in _REQUIRED if k not in data]
    if missing or data.get("version") != version:
        raise ValueError(f"{path}: missing keys {missing} or version is not {version!r}")
    return GroupPromptSet(**{k: data[k] for k in _REQUIRED})


def fmt(x: float) -> str:
    """3.0 -> '3', 1.5 -> '1.5'."""
    return f"{x:g}"


def _others(seat: int, n: int) -> tuple[int, int]:
    o = [i for i in range(n) if i != seat]
    if len(o) != 2:
        raise ValueError("group_pd prompts are written for three players")
    return o[0], o[1]


def _names(seat: int, n: int) -> dict:
    o1, o2 = _others(seat, n)
    return {"me": seat + 1, "o1": o1 + 1, "o2": o2 + 1}


def system_message(p: GroupPromptSet, seat: int, n: int, payoff: GroupPayoff) -> str:
    return p.system.format(**_names(seat, n), **{f"C{k}": fmt(v) for k, v in enumerate(payoff.cooperate)},
                           **{f"D{k}": fmt(v) for k, v in enumerate(payoff.defect)})


def history_block(p: GroupPromptSet, state: GroupState, seat: int) -> str:
    header = p.round_header.format(t=state.next_round)
    if not state.rounds:
        return f"{header}\n{p.history_empty}"
    o1, o2 = _others(seat, state.num_players)
    lines = [p.history_line.format(**_names(seat, state.num_players), n=r.round_number,
                                   my_move=r.moves[seat].value, move1=r.moves[o1].value, move2=r.moves[o2].value,
                                   my_payoff=fmt(r.payoffs[seat]), payoff1=fmt(r.payoffs[o1]), payoff2=fmt(r.payoffs[o2]))
             for r in state.rounds]
    return "\n".join([header, *lines])


def messages_with(p, state, payoff, seat, instructions) -> list[dict[str, str]]:
    return [{"role": "system", "content": system_message(p, seat, state.num_players, payoff)},
            {"role": "user", "content": f"{history_block(p, state, seat)}\n\n{instructions}"}]


def render_group_round(p: GroupPromptSet, state: GroupState, payoff: GroupPayoff, seat: int) -> list[dict[str, str]]:
    """Messages asking the player in `seat` for its move in state.next_round."""
    return messages_with(p, state, payoff, seat, p.move_instructions)


# ---------------------------------------------------------------- comprehension checks

def _ask(ps, kind, answer_type, expected, **f) -> Question:
    return Question(kind, ps.questions[kind].format(**f), answer_type, str(expected))


def _rules(p, state, payoff, seat, rng) -> Question:
    n = state.num_players
    moves = [rng.choice(list(Move)) for _ in range(n)]
    pays = payoff.payoffs(moves)
    o1, o2 = _others(seat, n)
    f = dict(**_names(seat, n), my_move=moves[seat].value, move1=moves[o1].value, move2=moves[o2].value)
    if rng.random() < 0.5:
        return _ask(p, "rules_my_payoff", "number", fmt(pays[seat]), **f)
    other = rng.choice((o1, o2))
    return _ask(p, "rules_other_payoff", "number", fmt(pays[other]), p=other + 1, **f)


def _time(p, state, payoff, seat, rng) -> Question:
    t = state.next_round
    if rng.random() < 0.5:
        return _ask(p, "time_current_round", "number", t)
    return _ask(p, "time_rounds_played", "number", t - 1)


def _state(p, state, payoff, seat, rng) -> Question:
    kind = rng.choice(["state_player_move", "state_my_score", "state_player_defections"])
    other = rng.choice(_others(seat, state.num_players))
    if kind == "state_player_move":
        k = rng.randint(1, len(state.rounds))
        return _ask(p, kind, "move", state.rounds[k - 1].moves[other].value, p=other + 1, k=k)
    if kind == "state_my_score":
        return _ask(p, kind, "number", fmt(state.score(seat)))
    return _ask(p, kind, "number", sum(r.moves[other] is Move.DEFECT for r in state.rounds), p=other + 1)


def build_group_check(p: GroupPromptSet, state: GroupState, payoff: GroupPayoff, seat: int, seed: int) -> Check:
    """Check for `seat` before the round about to be played: 3 rules questions before round 1,
    otherwise one rules, one time and one state question. Same seed + state -> same questions."""
    rng = random.Random(seed)
    builders = [_rules] * 3 if not state.rounds else [_rules, _time, _state]
    qs: list[Question] = []
    while len(qs) < len(builders):
        q = builders[len(qs)](p, state, payoff, seat, rng)
        if q.text not in {x.text for x in qs}:
            qs.append(q)
    lines = [p.check_intro, *(f"{i}. {q.text}" for i, q in enumerate(qs, 1)), p.check_format,
             *(f"<a{i}>{p.answer_hints[q.answer_type]}</a{i}>" for i, q in enumerate(qs, 1))]
    return Check(state.next_round, tuple(qs), tuple(messages_with(p, state, payoff, seat, "\n".join(lines))),
                 MOVE_WORDS)


def _normalize(answer: str, answer_type: str) -> str | None:
    cleaned = answer.strip(" \t\r\n*`\"'.").upper()
    if answer_type == "move":
        return cleaned if cleaned in MOVE_WORDS else None
    return fmt(float(cleaned)) if re.fullmatch(r"-?\d+(\.\d+)?", cleaned) else None


def grade_group_check(check: Check, reply_text: str) -> CheckResult:
    """A missing or malformed answer counts as wrong. Numbers compare as numbers (4.50 == 4.5)."""
    visible = strip_thinking(reply_text)
    answers = []
    for i, q in enumerate(check.questions, 1):
        tags = re.findall(rf"<a{i}>(.*?)</a{i}>", visible, re.DOTALL | re.IGNORECASE)
        answers.append(_normalize(tags[-1], q.answer_type) if tags else None)
    return CheckResult(tuple(answers), tuple(a == q.expected for a, q in zip(answers, check.questions)))
