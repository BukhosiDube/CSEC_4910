def strategy(my_moves, their_moves):
    n = len(their_moves)
    if n == 0:
        # The Player always opens with C
        return 0.99
    d_total = their_moves.count('D')
    if d_total == 0:
        # Opponent has been spotless: keep cooperating (tiny tremble rate)
        return 0.99
    last = their_moves[-1]
    c_rate = (n - d_total) / float(n)
    # An opponent who defected on the very first move is never trusted again
    if their_moves[0] == 'D':
        return 0.04 if last == 'C' else 0.01
    if last == 'D':
        # Fresh defection: punish (tit-for-tat style)
        return 0.02
    # Opponent defected earlier but cooperated last round.
    # Forgiveness depends on how cooperative the opponent has been overall.
    if c_rate >= 0.85:
        return 0.85
    if c_rate >= 0.70:
        return 0.35
    # Mostly-defecting or random opponent: stay in permanent defection
    return 0.04
