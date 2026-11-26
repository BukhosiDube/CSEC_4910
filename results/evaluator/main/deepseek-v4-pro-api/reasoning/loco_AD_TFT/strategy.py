def strategy(my_moves, their_moves):
    my = list(my_moves)
    th = list(their_moves)
    n = len(th)
    if n == 0:
        return 1.0

    coop_rate = sum(1 for x in th if x == 'C') / n

    # longest run of mutual cooperation
    max_mc = 0
    run = 0
    for i in range(n):
        if my[i] == 'C' and th[i] == 'C':
            run += 1
            if run > max_mc:
                max_mc = run
        else:
            run = 0

    # how the opponent reacts to my defections (same round)
    forg = 0   # I defected, opponent still cooperated (forgiving/exploitable)
    retal = 0  # I defected, opponent defected too (retaliatory)
    for i in range(n):
        if my[i] == 'D':
            if th[i] == 'C':
                forg += 1
            else:
                retal += 1

    # times my cooperation was exploited (I played C, they played D)
    exploited = sum(1 for i in range(n) if my[i] == 'C' and th[i] == 'D')

    # did an unprovoked probe defection of mine get punished?
    # (I defected from mutual cooperation and opponent defected same round)
    punished = False
    for t in range(1, n):
        if my[t] == 'D' and th[t] == 'D' and my[t-1] == 'C' and th[t-1] == 'C':
            punished = True

    # my defections in the last 5 rounds
    d5 = sum(1 for x in my[-5:] if x == 'D')

    # an unprovoked defection of mine within the last 3 rounds
    unprov = False
    for t in range(max(1, n - 3), n):
        if my[t] == 'D' and th[t-1] == 'C':
            unprov = True

    if th[-1] == 'D':
        # opponent defected last round
        # hopeless opponent: nearly always defects, no real cooperation ever
        if coop_rate < 0.25 and max_mc < 3:
            return 0.0
        if my[-1] == 'D':
            # mutual defection: consider a one-off peace offer
            streak = 0
            for i in range(n - 1, -1, -1):
                if my[i] == 'D' and th[i] == 'D':
                    streak += 1
                else:
                    break
            if (streak >= 2 and coop_rate >= 0.4 and exploited <= 1
                    and max_mc >= 3 and not punished):
                return 1.0
        return 0.0
    else:
        # opponent cooperated last round
        if my[-1] == 'C':
            # sneak probe: defect from mutual cooperation against a
            # forgiving opponent that has never really punished me
            if (forg >= 2 and forg > retal and (retal >= 1 or forg >= 3)
                    and d5 >= 2 and not punished):
                return 0.0
            return 1.0
        else:
            # I defected, they cooperated
            # exploitation lock: forgiving opponent + I keep defecting
            if forg >= 3 and d5 >= 2 and unprov and not punished:
                return 0.0
            # otherwise repent (end retaliation) if a cooperative
            # relationship exists and the opponent is genuinely cooperative
            if (coop_rate >= 0.5 and th[-1] == 'C'
                    and (max_mc >= 1 or n <= 3)):
                return 1.0
            return 0.0
