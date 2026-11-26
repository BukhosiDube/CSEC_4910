def strategy(my, th):
    n = len(my)
    if n == 0:
        return 1.0
    # Opponent never defected: keep cooperating
    if 'D' not in th:
        return 1.0
    # Opponent always defected: defect
    if 'C' not in th:
        return 0.0
    # Opponent locked into defection
    if n >= 3 and th[-3] == th[-2] == th[-1] == 'D':
        return 0.0

    w = th[-8:]
    opp_recent_c = w.count('C') / len(w)

    # Tit-for-tat detection: opponent mirrors my previous move, including
    # punishing my defections at least twice in the recent window.
    if n >= 6:
        m = min(8, n - 1)
        matches = 0
        dmatch = 0
        for j in range(1, m + 1):
            if th[n - j] == my[n - j - 1]:
                matches += 1
                if my[n - j - 1] == 'D':
                    dmatch += 1
        if (matches / m >= 0.85 and dmatch >= 2 and opp_recent_c >= 0.25
                and 'C' in my[-8:]):
            return 1.0

    # Conditional response statistics
    cc = cd = dc = dd = 0
    for i in range(1, n):
        if my[i - 1] == 'C':
            if th[i] == 'C':
                cc += 1
            else:
                cd += 1
        else:
            if th[i] == 'C':
                dc += 1
            else:
                dd += 1
    a = cc / (cc + cd) if cc + cd else 1.0  # P(opp C | my C)
    b = dc / (dc + dd) if dc + dd else 0.0  # P(opp C | my D)
    nd = dc + dd

    # Responsive opponent: rewards cooperation, punishes defection.
    # Cooperate, but punish a fresh exploitation with one round of D.
    if nd >= 1 and a >= 0.5 and b <= 0.4 and opp_recent_c >= 0.2:
        return 0.0 if (th[-1] == 'D' and my[-1] == 'C') else 1.0
    if nd == 0 and a >= 0.6:
        return 0.0 if (th[-1] == 'D' and my[-1] == 'C') else 1.0

    breach_rounds = [i + 1 for i in range(n) if my[i] == 'C' and th[i] == 'D']
    nb = len(breach_rounds)
    first_breach = breach_rounds[0] if breach_rounds else None

    streak = 0
    for x in reversed(my):
        if x == 'D':
            streak += 1
        else:
            break
    ostreak = 0
    for x in reversed(th):
        if x == 'D':
            ostreak += 1
        else:
            break
    opp_c_rate = th.count('C') / n

    if first_breach is None:
        # Their defections only ever followed my defections
        return 1.0 if th[-1] == 'C' else 0.0

    if first_breach <= 2:
        # Trust broken before any relationship was established: ruthless.
        if nb >= 2:
            return 0.0
        # Single breach: retaliate at least two rounds, then reconcile
        # only on clear renewed cooperation from the opponent.
        if th[-1] == 'C' and (streak >= 2 or (n >= 2 and th[-2] == 'C')):
            return 1.0
        if th[-1] == 'D' and my[-1] == 'D' and streak == 2 and opp_c_rate >= 0.5:
            return 1.0
        return 0.0

    # First breach happened after trust was established.
    if opp_c_rate >= 0.75:
        # Mostly cooperative opponent: retaliate one round per breach,
        # otherwise cooperate; give up after repeated breaches.
        if nb >= 3:
            return 0.0
        if th[-1] == 'D' and my[-1] == 'C':
            return 0.0
        if th[-1] == 'D' and my[-1] == 'D' and ostreak >= 2:
            return 0.0
        return 1.0
    else:
        # Noisy / uncooperative opponent: lock into defection quickly.
        if nb >= 2:
            return 0.0
        if th[-1] == 'C' and (my[-1] == 'C' or streak >= 2 or
                              (n >= 2 and th[-2] == 'C')):
            return 1.0
        return 0.0
