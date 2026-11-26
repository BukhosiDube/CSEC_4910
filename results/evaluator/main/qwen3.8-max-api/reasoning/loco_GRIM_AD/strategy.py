def strategy(my_moves, their_moves):
    my, th = my_moves, their_moves
    n = len(th)
    if n == 0:
        return 1.0
    if 'D' not in th:
        return 1.0

    d = th.count('D')
    rate = d / float(n)
    last = th[-1]
    first_d = th.index('D')

    # 1) Exploited twice within the first 10 rounds -> permanent defection.
    exploits10 = 0
    for i in range(min(10, n)):
        if my[i] == 'C' and th[i] == 'D':
            exploits10 += 1
    if exploits10 >= 2:
        return 0.0

    # 2) Sucker/exploit lock: I have defected many rounds in a row while the
    #    opponent has recently been mostly cooperative -> keep defecting.
    ds = 0
    for m in reversed(my):
        if m == 'D':
            ds += 1
        else:
            break
    if ds >= 5:
        recent = th[-10:]
        if recent.count('C') * 2 > len(recent):
            return 0.0

    # 3) Defection (distrust) mode.
    ever_high = False
    for i in range(n):
        if th[:i + 1].count('D') / float(i + 1) >= 0.3:
            ever_high = True
            break
    dmode = (first_d <= 1 and rate >= 0.15) or (rate >= 0.3) or (first_d >= 3 and ever_high)

    if dmode:
        if last == 'D':
            return 0.0
        # Opponent just cooperated.
        if my and my[-1] == 'C':
            # Continuing cooperation after a successful probe.
            return 1.0
        # One-time probe if the opponent's C follows a run of >= 2 defections.
        k = 0
        for i in range(n - 2, -1, -1):
            if th[i] == 'D':
                k += 1
            else:
                break
        probes = 0
        for i in range(1, n):
            if my[i] == 'C' and my[i - 1] == 'D':
                probes += 1
        if k >= 2 and probes == 0:
            return 1.0
        return 0.0

    # 4) Cooperative mode: Tit-for-Tat with limited forgiveness.
    if last == 'C':
        return 1.0
    # Opponent defected last round.
    if not my or my[-1] == 'C':
        return 0.0  # punish
    # Mutual defection: attempt reconciliation, unless a previous attempt
    # (my C right after my D) was met with defection.
    for i in range(1, n):
        if my[i] == 'C' and my[i - 1] == 'D' and th[i] == 'D':
            return 0.0
    return 0.5
