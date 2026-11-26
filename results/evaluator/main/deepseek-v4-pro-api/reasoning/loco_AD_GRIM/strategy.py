def strategy(my_moves, their_moves):
    my, th = my_moves, their_moves
    if not th:
        return 1.0
    n = len(th)
    last_t, last_m = th[-1], my[-1]

    def coop_rate(seq):
        return seq.count('C') / len(seq) if seq else 0.0

    def failed_probe():
        # a cooperative offer made after mutual defection that was met with D
        for i in range(1, n):
            if my[i] == 'C' and th[i] == 'D' and my[i-1] == 'D' and th[i-1] == 'D':
                return True
        return False

    if last_t == 'D':
        # Retaliate / protect against defection, but allow one peace probe:
        # after at least two rounds of mutual D, if the opponent has been
        # reasonably cooperative overall and no previous probe was punished.
        if (last_m == 'D' and n >= 2 and my[-2] == 'D' and th[-2] == 'D'
                and not failed_probe() and coop_rate(th) >= 0.55):
            return 1.0
        return 0.0

    # Opponent cooperated last round.
    if last_m == 'C':
        # stable mutual cooperation
        return 1.0

    # I defected last round and the opponent cooperated: forgive or exploit?
    if th.count('D') <= 2:
        # only rare defections so far -> give benefit of the doubt
        return 1.0
    # Highly cooperative opponent (near tit-for-tat partner): restore cooperation.
    if coop_rate(th) >= 0.85 and coop_rate(th[-10:]) >= 0.8:
        return 1.0
    # Opponent that defects when I defect (retaliatory / regime-change signal):
    # reciprocate its cooperation.
    after_myD = [th[i+1] for i in range(n - 1) if my[i] == 'D']
    if after_myD and after_myD.count('C') / len(after_myD) <= 0.35:
        return 1.0
    # Otherwise the opponent keeps cooperating regardless of my defections
    # (non-retaliatory / unreliable): keep defecting.
    return 0.0
