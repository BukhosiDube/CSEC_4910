def strategy(my_moves, their_moves):
    n = len(my_moves)
    if n == 0:
        return 1.0

    my = list(my_moves)
    th = list(their_moves)

    # Permanent exploitation mode: once the opponent has cooperated for three
    # consecutive rounds while the Player was defecting, the Player defects forever.
    for i in range(n - 2):
        if my[i] == 'D' and th[i] == 'C' and \
           my[i+1] == 'D' and th[i+1] == 'C' and \
           my[i+2] == 'D' and th[i+2] == 'C':
            return 0.0

    d_count = sum(1 for x in th if x == 'D')
    coop_frac = 1.0 - d_count / float(n)
    early_bad = 'D' in th[:3]

    if th[-1] == 'D':
        # Tit-for-tat retaliation, with occasional probes to restore cooperation.
        streak = 0
        for i in range(n - 1, -1, -1):
            if my[i] == 'D' and th[i] == 'D':
                streak += 1
            else:
                break
        if n <= 8 and streak >= 1 and 'C' in th:
            return 0.35   # early attempt to rebuild cooperation vs a noisy opponent
        if streak >= 2 and coop_frac > 0.15:
            return 0.08   # periodic probe vs an opponent that used to cooperate
        if streak >= 10:
            return 0.02   # rare blind probe even against persistent defectors
        return 0.0        # straight retaliation

    # Opponent cooperated last round.
    if d_count == 0:
        return 1.0        # opponent has never defected: keep cooperating

    if my[-1] == 'C':
        if coop_frac < 0.3:
            return 0.5    # rare cooperation from a persistent defector: costly signal
        return 1.0        # normal mutual cooperation

    # The Player defected last round and the opponent still cooperated.
    if early_bad:
        return 0.25       # untrustworthy opponent: mostly keep defecting
    return 0.8            # generally nice opponent: usually forgive (tit-for-tat)
