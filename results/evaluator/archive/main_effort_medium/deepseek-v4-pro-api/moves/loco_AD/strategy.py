def strategy(my_moves, their_moves):
    n = len(their_moves)
    if n == 0:
        return 0.99
    my = list(my_moves)
    th = list(their_moves)

    # 'betrayals': opponent defects right after a round of mutual cooperation.
    # Trust is slowly rebuilt by rounds of mutual cooperation.
    betray = 0
    for i in range(n):
        if my[i] == 'C' and th[i] == 'C':
            if betray > 0:
                betray -= 1
        elif th[i] == 'D' and i > 0 and my[i-1] == 'C' and th[i-1] == 'C':
            betray += 1

    # failed reconciliation attempts: I played C after having defected, and got stung
    rej = 0
    for i in range(1, n):
        if my[i] == 'C' and th[i] == 'D' and my[i-1] == 'D':
            rej += 1

    # opponent's D-run immediately preceding its final C-run
    j = n - 1
    while j >= 0 and th[j] == 'C':
        j -= 1
    ds = 0
    while j >= 0 and th[j] == 'D':
        ds += 1
        j -= 1

    # my own trailing D-run (inertia toward staying defected)
    myds = 0
    for c in reversed(my):
        if c == 'D':
            myds += 1
        else:
            break

    crate = th.count('C') / float(n)
    opp_last = th[-1]
    my_last = my[-1]

    if opp_last == 'C':
        if my_last == 'C':
            # cooperation is flowing: keep cooperating, less if betrayed often
            p = 0.94 * (0.7 ** betray)
        else:
            # I defected last round but opponent cooperated: consider reconciling
            if th.count('D') == 0:
                p = 0.85  # opponent has never defected: my D was just noise
            else:
                p = 0.25 + 0.35 * crate + 0.02 * ds
                p *= (0.7 ** betray) * (0.45 ** rej)
                if myds >= 3:
                    p *= 0.6 ** (myds - 2)
                if p > 0.8:
                    p = 0.8
    else:
        # opponent defected last round: defect
        p = 0.04
        if my_last == 'C' and n >= 2 and my[-2] == 'D':
            # an attempt at reconciliation is in progress: maybe persist one round
            p = 0.35 * (0.7 ** rej)
        else:
            recent_c = (n >= 2 and th[-2] == 'C') or (n >= 3 and th[-3] == 'C')
            if recent_c:
                p = 0.3 * (0.7 ** rej)
        # one-time olive branch against an opponent that has never cooperated
        if (th.count('C') == 0 and n == 26) or ds >= 25:
            p = 0.75

    if p < 0.01:
        p = 0.01
    if p > 0.97:
        p = 0.97
    return p
