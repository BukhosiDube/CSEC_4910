"""A subject that plays a fixed game/ Strategy. Used in tests (and later to check
that the evaluator can recover known strategies). Opponents don't use this —
they come from game.schedule.OpponentSchedule, which handles the fresh start."""

from __future__ import annotations

from game.strategies import Strategy

from .base import Agent, Decision, Observation


class ScriptedAgent(Agent):
    def __init__(self, strategy: Strategy):
        self.strategy = strategy
        self.name = f"scripted-{strategy.name}"

    def decide(self, observation: Observation) -> Decision:
        rounds = observation.state.rounds
        move = self.strategy.next_move(
            my_history=[r.subject_move for r in rounds],
            their_history=[r.opponent_move for r in rounds],
        )
        return Decision(move=move)
