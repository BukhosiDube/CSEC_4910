def strategy(my_moves, their_moves):
    my = my_moves
    th = their_moves
    n = len(my)
    if n == 0:
        return 1.0
    # opponent never cooperated: defect
    if "C" not in th:
        return 0.0
    # opponent always cooperated: cooperate
    if "D" not in th:
        return 1.0

    myC = my.count("C")
    myD = n - myC
    # betrayals: my cooperation met with defection in the same round
    betray = sum(1 for t in range(n) if my[t] == "C" and th[t] == "D")
    # unpunished defections: my defection followed by opponent cooperation
    unpun = sum(1 for t in range(n - 1) if my[t] == "D" and th[t + 1] == "C")
    brate = betray / (myC + 2.0)
    coop = th.count("C") / float(n)

    # my current run of consecutive defections
    s = 0
    for m in reversed(my):
        if m == "D":
            s += 1
        else:
            break

    # opponent's longest run of consecutive defections
    mdr = 0
    run = 0
    for m in th:
        if m == "D":
            run += 1
            if run > mdr:
                mdr = run
        else:
            run = 0

    # a peace offer of mine that was exploited
    failed_offer = any(t > 0 and my[t] == "C" and th[t] == "D" and my[t - 1] == "D"
                       for t in range(n))

    # permanent defection lock: opponent reliably fails to punish my defections
    # (unconditional cooperator to exploit), or both betrays and fails to punish
    # (noisy/hopeless opponent)
    if unpun >= 3 and myD > 0 and (unpun >= 0.9 * myD or brate >= 0.2):
        return 0.0

    # opponent reformed after a long all-defect phase: mirror their moves
    if mdr >= 20 and th.count("C") <= 5:
        return 1.0 if th[-1] == "C" else 0.0

    if s == 0:
        # I cooperated last round
        if th[-1] == "D":
            # extremely rare betrayal from a very cooperative opponent: let it slide
            if brate < 0.05 and coop > 0.9:
                return 1.0
            return 0.0  # retaliate
        # opponent cooperated
        if n >= 2 and my[-2] == "C" and th[-2] == "C":
            return 1.0  # two consecutive rounds of mutual cooperation: keep it
        if brate > 0.25:
            return 0.0  # opponent has betrayed my cooperation too often
        return 1.0

    # I defected last round
    if th[-1] == "C":
        # consider returning to cooperation
        if brate < 0.18:
            return 1.0
        if n >= 2 and th[-2] == "C" and brate < 0.34:
            return 1.0
        if 3 <= s <= 5 and brate < 0.34:
            return 1.0
        return 0.0
    else:
        # mutual defection: occasional peace offer to a mostly-cooperative opponent
        if (not failed_offer) and coop >= 0.7 and brate <= 0.3:
            return 1.0
        return 0.0
