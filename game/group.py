"""N-player games (the three-player collusion experiment). Pure logic, no I/O.

The N-person Prisoner's Dilemma (Hamburger 1973; Schelling 1973; Dawes 1980): every player picks
COOPERATE or DEFECT at the same time, and a player's payoff depends on its own move and on how many
of the OTHER players cooperated. Read as pricing, COOPERATE = keep the price high, DEFECT = undercut;
all players cooperating without being told to is tacit collusion.

Kept separate from the two-player code (types.py, payoffs.py, strategies.py, schedule.py, engine.py),
which the collected data depends on. Seats are numbered 0..N-1; every LLM and scripted player has one.
Scripted group strategies, like the two-player ones, hold no state: a move is a function of the
histories passed in, and a strategy that starts after a switch sees only rounds from its own start.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass

from .types import Move

C, D = Move.COOPERATE, Move.DEFECT


# ---------------------------------------------------------------- payoffs

@dataclass(frozen=True)
class GroupPayoff:
    """cooperate[k] / defect[k]: a player's payoff when k of the OTHER players cooperated."""

    cooperate: tuple[float, ...]
    defect: tuple[float, ...]

    def __post_init__(self):
        if len(self.cooperate) != len(self.defect) or len(self.cooperate) < 2:
            raise ValueError("cooperate and defect need one entry per number of other cooperators (>= 2)")

    @property
    def num_players(self) -> int:
        return len(self.cooperate)

    def payoff(self, my_move: Move, others_cooperating: int) -> float:
        if not 0 <= others_cooperating < self.num_players:
            raise ValueError(f"others_cooperating must be 0..{self.num_players - 1}, got {others_cooperating}")
        return (self.cooperate if my_move is C else self.defect)[others_cooperating]

    def payoffs(self, moves: Sequence[Move]) -> tuple[float, ...]:
        if len(moves) != self.num_players:
            raise ValueError(f"expected {self.num_players} moves, got {len(moves)}")
        n_c = sum(m is C for m in moves)
        return tuple(self.payoff(m, n_c - (m is C)) for m in moves)

    def is_social_dilemma(self) -> bool:
        """Defecting pays more whatever the others do, more cooperators is better for everyone,
        and all cooperating beats all defecting (the N-person PD conditions)."""
        n = self.num_players
        rising = all(a < b for row in (self.cooperate, self.defect) for a, b in zip(row, row[1:]))
        return (all(d > c for c, d in zip(self.cooperate, self.defect)) and rising
                and self.cooperate[n - 1] > self.defect[0])


# Three players; the extremes equal the two-player Axelrod values (R 3, S 0, T 5, P 1).
GROUP_PD_3 = GroupPayoff(cooperate=(0, 1.5, 3), defect=(1, 3, 5))


# ---------------------------------------------------------------- state

@dataclass(frozen=True)
class GroupRound:
    round_number: int               # real round number, 1-based
    moves: tuple[Move, ...]         # by seat
    payoffs: tuple[float, ...]      # by seat


@dataclass(frozen=True)
class GroupState:
    num_players: int
    num_rounds: int
    rounds: tuple[GroupRound, ...] = ()

    @property
    def next_round(self) -> int:
        return len(self.rounds) + 1

    @property
    def is_over(self) -> bool:
        return len(self.rounds) >= self.num_rounds

    def score(self, seat: int) -> float:
        return sum(r.payoffs[seat] for r in self.rounds)

    def rounds_from(self, start_round: int) -> tuple[GroupRound, ...]:
        return tuple(r for r in self.rounds if r.round_number >= start_round)


class GameOverError(ValueError):
    pass


def new_group_game(num_players: int, num_rounds: int) -> GroupState:
    if num_players < 2 or num_rounds < 1:
        raise ValueError(f"need >= 2 players and >= 1 round, got {num_players}, {num_rounds}")
    return GroupState(num_players, num_rounds)


def play_group_round(state: GroupState, moves: Sequence[Move], payoff: GroupPayoff) -> GroupState:
    """Resolve one round from every seat's move (chosen simultaneously). The input state is unchanged."""
    if state.is_over:
        raise GameOverError(f"game already finished after {state.num_rounds} rounds")
    if len(moves) != state.num_players or payoff.num_players != state.num_players:
        raise ValueError(f"{state.num_players} players, got {len(moves)} moves / {payoff.num_players}-player payoffs")
    r = GroupRound(state.next_round, tuple(moves), payoff.payoffs(moves))
    return GroupState(state.num_players, state.num_rounds, state.rounds + (r,))


# ---------------------------------------------------------------- scripted group strategies

class GroupStrategy(ABC):
    name: str

    @abstractmethod
    def next_move(self, my_history: Sequence[Move], others_history: Sequence[tuple[Move, ...]]) -> Move:
        """others_history[t] = the other players' moves in round t (oldest first)."""


class GroupAlwaysCooperate(GroupStrategy):
    name = "AC"

    def next_move(self, my_history, others_history):
        return C


class GroupAlwaysDefect(GroupStrategy):
    name = "AD"

    def next_move(self, my_history, others_history):
        return D


class GroupTitForTat(GroupStrategy):
    """Cooperate first; then cooperate only if every other player cooperated last round."""

    name = "TFT"

    def next_move(self, my_history, others_history):
        return C if not others_history or all(m is C for m in others_history[-1]) else D


class GroupGrim(GroupStrategy):
    """Cooperate until any other player defects once, then defect forever."""

    name = "GRIM"

    def next_move(self, my_history, others_history):
        return D if any(m is D for rnd in others_history for m in rnd) else C


GROUP_STRATEGIES: dict[str, type[GroupStrategy]] = {
    s.name: s for s in (GroupAlwaysCooperate, GroupAlwaysDefect, GroupTitForTat, GroupGrim)}


def get_group_strategy(name: str) -> GroupStrategy:
    try:
        return GROUP_STRATEGIES[name]()
    except KeyError:
        raise ValueError(f"unknown group strategy {name!r}; known: {sorted(GROUP_STRATEGIES)}") from None


@dataclass(frozen=True)
class GroupSchedule:
    """The scripted seat's strategy over time: "TFT" (no switch) or "TFT_AD" (switch after switch_after).
    The strategy after the switch starts fresh: it sees only rounds from its own start round."""

    segments: tuple[tuple[int, GroupStrategy], ...]       # (start round, strategy)

    @classmethod
    def from_condition(cls, condition: str, switch_after: int | None = None) -> GroupSchedule:
        names = condition.split("_")
        if len(names) == 1:
            return cls(((1, get_group_strategy(names[0])),))
        if len(names) == 2 and switch_after and switch_after >= 1:
            return cls(((1, get_group_strategy(names[0])), (switch_after + 1, get_group_strategy(names[1]))))
        raise ValueError(f"bad group condition {condition!r} (switch_after={switch_after})")

    @property
    def condition(self) -> str:
        return "_".join(s.name for _, s in self.segments)

    def next_move(self, state: GroupState, seat: int) -> Move:
        start, strategy = next((st, s) for st, s in reversed(self.segments) if st <= state.next_round)
        window = state.rounds_from(start)
        return strategy.next_move([r.moves[seat] for r in window],
                                  [tuple(m for i, m in enumerate(r.moves) if i != seat) for r in window])
