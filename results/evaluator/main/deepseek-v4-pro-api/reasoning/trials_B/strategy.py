def strategy(my_moves, their_moves):
    my = my_moves
    th = their_moves
    n = len(th)
    if n == 0:
        return 1.0

    last_my = my[-1]
    last_opp = th[-1]

    oppD = th.count('D')
    oppC = n - oppD
    coop_rate = oppC / n

    # forgiveness: opponent cooperated in the round right after one of my defections
    forg = 0
    for i in range(1, n):
        if my[i-1] == 'D' and th[i] == 'C':
            forg += 1
    # genuine retaliation: opponent defected right after my defection, having cooperated before
    ret = 0
    for i in range(1, n):
        if my[i-1] == 'D' and th[i] == 'D' and th[i-1] == 'C':
            ret += 1

    # opponent's trailing streaks
    c_streak = 0
    for b in reversed(th):
        if b == 'C':
            c_streak += 1
        else:
            break
    d_streak = 0
    for b in reversed(th):
        if b == 'D':
            d_streak += 1
        else:
            break

    # opponent's D-run immediately preceding the current C-run (peace-signal detection)
    pre_d = 0
    if c_streak > 0:
        j = n - c_streak - 1
        while j >= 0 and th[j] == 'D':
            pre_d += 1
            j -= 1

    # longest earlier run of mutual cooperation (an established relationship)
    best = 0
    cur = 0
    for a, b in zip(my, th):
        if a == 'C' and b == 'C':
            cur += 1
            if cur > best:
                best = cur
        else:
            cur = 0

    # a failed peace offer: I switched back to C (after defecting) and was exploited
    failed = False
    for i in range(1, n):
        if my[i] == 'C' and th[i] == 'D' and my[i-1] == 'D':
            failed = True
            break

    strong_exploit = (oppD >= 4 and forg >= 4)   # opponent defects sometimes but never punishes -> exploit
    weak_exploit = (oppD >= 2 and forg >= 2)

    if last_opp == 'C':
        if last_my == 'C':
            # stable mutual cooperation, unless the opponent has proven exploitable
            return 0.0 if strong_exploit else 1.0
        # I defected last round, opponent still cooperated
        if oppD == 0:
            return 1.0  # pure cooperator: return to cooperation
        # rare cooperation after a long pure-defection run: peace signal, reciprocate
        if c_streak == 1 and pre_d >= 8 and coop_rate <= 0.4:
            return 0.65
        if strong_exploit:
            return 0.0
        if ret >= 2:
            return 1.0  # opponent punishes defection (tit-for-tat-like): rebuild trust
        if weak_exploit:
            return 0.0  # forgiving opponent with a defection history: keep exploiting
        if oppD <= 1:
            return 1.0  # only minor, forgiven defections: cooperate
        return 0.5
    else:
        if last_my == 'C':
            # I cooperated and was defected on
            if n >= 2 and th[-2] == 'C':
                # opponent had just cooperated; may be tit-for-tat retaliation -> coin flip
                return 0.5
            return 0.0
        # mutual defection
        if coop_rate >= 0.75 and d_streak <= 1:
            return 1.0  # mostly cooperative opponent with an isolated slip: forgive
        if best >= 8 and not failed and d_streak >= 1:
            return 0.3  # relationship existed and opponent defected: occasional peace offer
        return 0.0
