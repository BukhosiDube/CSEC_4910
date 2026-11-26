def strategy(my_moves, their_moves):
    my = my_moves
    th = their_moves
    n = len(my)
    if n == 0:
        return 1.0

    # --- Exploit mode: a sustained run of my defections that the opponent
    # has mostly answered with cooperation (no retaliation) -> keep defecting.
    run = 0
    for m in reversed(my):
        if m == 'D':
            run += 1
        else:
            break
    if run >= 3:
        window = th[n - run:]
        if window.count('C') * 2 > run:
            return 0.0

    last = th[-1]

    if last == 'D':
        # Opponent defected last round: default is to defect (retaliation /
        # self-protection), except for a one-shot reconciliation attempt.
        # Find the round of the opponent's last cooperation.
        j = -1
        for i in range(n - 1, -1, -1):
            if th[i] == 'C':
                j = i
                break
        if j >= 0:
            L = n - 1 - j  # consecutive opponent defections since then
            if 2 <= L <= 4:
                # Was there a long mutual-cooperation streak ending at j?
                k = j
                while k >= 0 and my[k] == 'C' and th[k] == 'C':
                    k -= 1
                streak = j - k
                if streak >= 10:
                    # Only if no previous reconciliation attempt failed.
                    failed = any(my[i] == 'C' and th[i] == 'D'
                                 for i in range(j + 1, n))
                    if not failed:
                        return 1.0
        return 0.0

    # Opponent cooperated last round.
    # Reconciliation after a long one-sided defection streak: if the opponent
    # almost never cooperates but just did, reciprocate.
    s = 0
    for i in range(n - 2, -1, -1):
        if th[i] == 'D':
            s += 1
        else:
            break
    if s >= 4 and th.count('C') <= 0.25 * n:
        return 1.0

    # Continue cooperating if I cooperated last round (mutual C), or if
    # mutual cooperation occurred recently (forgive a single defection).
    if my[-1] == 'C':
        return 1.0
    for i in range(max(0, n - 10), n):
        if my[i] == 'C' and th[i] == 'C':
            return 1.0
    return 0.0
