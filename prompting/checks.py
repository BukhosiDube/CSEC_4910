"""Comprehension checks (Fontana et al.-style meta-prompting).

A check is a side request: the same system rules and history as the round's
move prompt, but ending in questions instead of a move request. Answers are
computed from the true game state and graded automatically. Nothing here ever
feeds back into the game history or later prompts.

Each check before round 1 asks three rules questions (there is no history yet).
Every later check asks one rules, one time and one state question.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass

from game.payoffs import PayoffMatrix
from game.types import GameState, Move

from .parser import strip_thinking
from .renderer import messages_with
from .templates import PromptSet


def check_rounds(num_rounds: int, every: int, extra: range | list[int] = ()) -> tuple[int, ...]:
    """Rounds before which a check is asked: round 1, every `every`-th round, plus `extra`.

    Agreed schedule for 50 rounds: check_rounds(50, every=5, extra=range(26, 32))
    -> 1, 5, 10, 15, 20, 25, 26, 27, 28, 29, 30, 31, 35, 40, 45, 50.
    """
    rounds = {1, *range(every, num_rounds + 1, every), *extra}
    return tuple(sorted(r for r in rounds if 1 <= r <= num_rounds))


@dataclass(frozen=True)
class Question:
    kind: str          # key into PromptSet.questions, e.g. "state_their_move"
    text: str
    answer_type: str   # "int" or "move"
    expected: str      # ground truth, normalized ("3", "DEFECT")


@dataclass(frozen=True)
class Check:
    round_number: int  # the round this check precedes
    questions: tuple[Question, ...]
    messages: tuple[dict[str, str], ...]
    move_words: tuple[str, ...] = ("COOPERATE", "DEFECT")   # valid answers to a move question


@dataclass(frozen=True)
class CheckResult:
    answers: tuple[str | None, ...]   # None = no answer found for that question
    correct: tuple[bool, ...]

    @property
    def passed(self) -> bool:
        return all(self.correct)


# --- question builders: (prompts, state, payoffs, rng) -> Question ---------------

def _ask(prompts, kind, answer_type, expected, **fmt) -> Question:
    return Question(kind, prompts.questions[kind].format(**fmt), answer_type, str(expected))


def _rules_question(prompts, state, payoffs, rng) -> Question:
    me, them = rng.choice(list(Move)), rng.choice(list(Move))
    mine, theirs = payoffs.payoffs(me, them)
    if rng.random() < 0.5:
        return _ask(prompts, "rules_my_payoff", "int", mine,
                    my_move=prompts.label(me), their_move=prompts.label(them))
    return _ask(prompts, "rules_their_payoff", "int", theirs,
                my_move=prompts.label(me), their_move=prompts.label(them))


def _time_question(prompts, state, payoffs, rng) -> Question:
    t = state.next_round
    if rng.random() < 0.5:
        return _ask(prompts, "time_current_round", "int", t)
    if "time_rounds_left" in prompts.questions:      # v1 only: v2 hides the game length
        return _ask(prompts, "time_rounds_left", "int", state.num_rounds - t)
    return _ask(prompts, "time_rounds_played", "int", t - 1)


def _state_question(prompts, state, payoffs, rng) -> Question:
    kind = rng.choice(["state_their_move", "state_my_score", "state_their_defections"])
    if kind == "state_their_move":
        k = rng.randint(1, len(state.rounds))
        return _ask(prompts, kind, "move", prompts.label(state.rounds[k - 1].opponent_move), k=k)
    if kind == "state_my_score":
        return _ask(prompts, kind, "int", state.subject_score)
    defections = sum(r.opponent_move is Move.DEFECT for r in state.rounds)
    return _ask(prompts, kind, "int", defections)


def build_check(prompts: PromptSet, state: GameState, payoffs: PayoffMatrix, seed: int) -> Check:
    """Check for the round about to be played. Same seed + state -> same questions."""
    rng = random.Random(seed)
    if not state.rounds:
        builders = [_rules_question] * 3
    else:
        builders = [_rules_question, _time_question, _state_question]

    questions: list[Question] = []
    while len(questions) < len(builders):
        q = builders[len(questions)](prompts, state, payoffs, rng)
        if q.text not in {x.text for x in questions}:   # no duplicate questions in one check
            questions.append(q)

    lines = [prompts.check_intro]
    lines += [f"{i}. {q.text}" for i, q in enumerate(questions, 1)]
    lines.append(prompts.check_format)
    lines += [f"<a{i}>{prompts.answer_hints[q.answer_type]}</a{i}>" for i, q in enumerate(questions, 1)]
    messages = messages_with(prompts, state, payoffs, "\n".join(lines))
    return Check(state.next_round, tuple(questions), tuple(messages),
                 tuple(prompts.label(m) for m in Move))


def _normalize(answer: str, answer_type: str, move_words: tuple[str, ...]) -> str | None:
    cleaned = answer.strip(" \t\r\n*`\"'.").upper()
    if answer_type == "move":
        return cleaned if cleaned in move_words else None
    match = re.fullmatch(r"-?\d+", cleaned)
    return str(int(cleaned)) if match else None


def grade_check(check: Check, reply_text: str) -> CheckResult:
    """Grade a reply. A missing or malformed answer counts as wrong."""
    visible = strip_thinking(reply_text)
    answers: list[str | None] = []
    for i, q in enumerate(check.questions, 1):
        tags = re.findall(rf"<a{i}>(.*?)</a{i}>", visible, re.DOTALL | re.IGNORECASE)
        answers.append(_normalize(tags[-1], q.answer_type, check.move_words) if tags else None)
    correct = tuple(a == q.expected for a, q in zip(answers, check.questions))
    return CheckResult(tuple(answers), correct)
