def strategy(my_moves, their_moves):
    th = their_moves
    my = my_moves
    n = len(th)
    if n == 0:
        return 1.0  # cooperate on the first round

    ccount = th.count('C')
    coop_rate = ccount / n

    # length of opponent's trailing defection streak
    dstreak = 0
    for m in reversed(th):
        if m == 'D':
            dstreak += 1
        else:
            break

    if th[-1] == 'D':
        # long mutual-defection spell against a formerly cooperative opponent:
        # sometimes attempt reconciliation
        if dstreak >= 2 and ccount >= 5 and my and my[-1] == 'D':
            return 0.5
        # single defection from a very reliable opponent: chance to re-cooperate
        if dstreak == 1 and my and my[-1] == 'D' and n >= 5 and coop_rate < 0.2:
            return 0.5
        # otherwise: retaliate / stay defecting
        return 0.0

    # opponent cooperated last round
    if not my or my[-1] == 'C':
        # mutual cooperation intact (or opponent just forgave us)
        return 1.0

    # I defected last round but opponent cooperated
    cstreak = 0
    for m in reversed(th):
        if m == 'C':
            cstreak += 1
        else:
            break
    if cstreak >= 3:
        # opponent cooperates persistently while being exploited -> keep defecting
        return 0.0
    if n >= 4 and ccount / n >= 1.0 / 3.0:
        # opponent's overall record is too unreliable to forgive
        return 0.0
    # a single C after a defection from a mostly-cooperative opponent -> forgive
    return 1.0
