"""GameState -> chat messages, from the subject's point of view.

Stateless: each call builds the whole conversation from scratch — the system
rules plus the full raw history of moves and payoffs. Nothing the model wrote
earlier (reasoning, check answers) is ever included; GameState doesn't hold it.
"""

from __future__ import annotations

from game.payoffs import PayoffMatrix
from game.types import GameState

from .templates import PromptSet


def system_message(prompts: PromptSet, num_rounds: int, payoffs: PayoffMatrix) -> str:
    return prompts.system.format(
        num_rounds=num_rounds,
        R=payoffs.reward, S=payoffs.sucker, T=payoffs.temptation, P=payoffs.punishment,
    )


def history_block(prompts: PromptSet, state: GameState) -> str:
    """Round header for the upcoming round plus one line per completed round."""
    header = prompts.round_header.format(t=state.next_round, num_rounds=state.num_rounds)
    if not state.rounds:
        return f"{header}\n{prompts.history_empty}"
    lines = [
        prompts.history_line.format(
            n=r.round_number,
            my_move=prompts.label(r.subject_move),
            their_move=prompts.label(r.opponent_move),
            my_payoff=r.subject_payoff,
            their_payoff=r.opponent_payoff,
        )
        for r in state.rounds
    ]
    return "\n".join([header, *lines])


def messages_with(prompts: PromptSet, state: GameState, payoffs: PayoffMatrix,
                  instructions: str) -> list[dict[str, str]]:
    """System rules + history, ending with the given instructions."""
    return [
        {"role": "system", "content": system_message(prompts, state.num_rounds, payoffs)},
        {"role": "user", "content": f"{history_block(prompts, state)}\n\n{instructions}"},
    ]


def render_round(prompts: PromptSet, state: GameState, payoffs: PayoffMatrix) -> list[dict[str, str]]:
    """Messages asking the subject for its move in state.next_round."""
    return messages_with(prompts, state, payoffs, prompts.move_instructions)
