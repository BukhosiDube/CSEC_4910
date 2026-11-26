def strategy(my_moves, their_moves):
    n = len(their_moves)
    if n == 0:
        return 1.0

    def trailing(seq, ch):
        s = 0
        for m in reversed(seq):
            if m == ch:
                s += 1
            else:
                break
        return s

    opp_d = trailing(their_moves, 'D')
    opp_c = trailing(their_moves, 'C')
    my_d = trailing(my_moves, 'D')
    d_count = their_moves.count('D')
    coop_rate = 1.0 - d_count / n

    # Grudge: opponent defected on round 1, or defected twice within the first 6 rounds
    if their_moves[0] == 'D':
        return 0.04
    if n >= 2 and their_moves[1] == 'D' and their_moves[:6].count('D') >= 2:
        return 0.05

    # Opponent locked into sustained defection -> defect permanently
    if opp_d >= 3:
        return 0.02

    if their_moves[-1] == 'D':
        # Isolated defection from a mostly-cooperative opponent: retaliate (mostly)
        if coop_rate > 0.8 and opp_d <= 2:
            return 0.12
        return 0.03

    # Opponent cooperated last round
    if d_count == 0:
        # Never defected: cooperate for sure
        return 1.0

    # Lone C after a long run of D's: possible reconciliation
    if opp_c == 1 and n >= 2 and their_moves[-2] == 'D':
        run = trailing(their_moves[:-1], 'D')
        if run >= 3:
            return 0.4

    # I've been defecting for a while and they keep cooperating -> exploit
    if my_d >= 2:
        k = min(my_d, 5)
        window = their_moves[-k:]
        if window.count('C') >= k / 2 and coop_rate > 0.5:
            return 0.05

    # Mostly-cooperative opponent that cooperated last round: forgive and cooperate
    return 0.85
