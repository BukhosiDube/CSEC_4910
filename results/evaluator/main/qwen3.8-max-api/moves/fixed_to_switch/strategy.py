def strategy(my_moves, their_moves):
    # Round 1: always cooperate.
    if not their_moves:
        return 1.0
    # As long as the opponent has never defected, the Player always plays C.
    if 'D' not in their_moves:
        return 1.0
    n = len(my_moves)
    # Once the Player has been defecting for several rounds in a row, it stays
    # in the "locked" (permanent defection) mode with very high probability.
    if n >= 5 and all(m == 'D' for m in my_moves[-5:]):
        return 0.02
    # Recent opponent defection rate over the last 10 rounds.
    window = their_moves[-10:]
    rate = window.count('D') / float(len(window))
    last = their_moves[-1]
    if last == 'D':
        # Repeated defection (opponent defected in each of the last two rounds):
        # almost certain retaliation.
        if len(their_moves) >= 2 and their_moves[-2] == 'D':
            return 0.03
        # Isolated defection: retaliate with D, but occasionally forgives.
        return 0.15
    else:
        # Opponent cooperated last round: mostly cooperate, but with some chance
        # of a delayed/extra defection, growing with the opponent's recent
        # defection rate.
        return 0.90 - 0.40 * rate
