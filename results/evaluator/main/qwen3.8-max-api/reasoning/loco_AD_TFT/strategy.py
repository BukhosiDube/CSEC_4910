def strategy(my_moves, their_moves):
    n = len(my_moves)
    if n == 0:
        return 1.0
    my, opp = my_moves, their_moves

    # has the opponent ever cooperated?
    opp_c = sum(1 for x in opp if x == 'C')

    # length of my current consecutive-D streak
    s = 0
    for x in reversed(my):
        if x == 'D':
            s += 1
        else:
            break

    # 'exploited forgiveness': I played C right after a D of mine (a peace
    # offering / return to cooperation) and the opponent defected on it.
    exploited = any(
        i >= 1 and my[i] == 'C' and my[i - 1] == 'D' and opp[i] == 'D'
        for i in range(n)
    )

    # 'refused exit': I once had a long D-streak (>=4) while the opponent
    # cooperated, and I still kept defecting.
    refused = False
    for i in range(3, n):
        if (my[i] == 'D' and opp[i] == 'C'
                and my[i - 1] == 'D' and my[i - 2] == 'D' and my[i - 3] == 'D'):
            refused = True
            break

    # Case 1: I cooperated last round.
    if my[-1] == 'C':
        if opp[-1] == 'C':
            return 0.98          # keep cooperating
        return 0.03              # opponent defected -> retaliate

    # Case 2: I'm in a short punishment phase (D-streak 1..3).
    if s <= 3:
        if opp[-1] == 'C':
            # opponent cooperated under punishment -> forgive (less likely
            # if a previous peace offering was exploited)
            return 0.30 if exploited else 0.75
        # mutual defection
        if opp_c == 0:
            return 0.0           # never cooperate with a pure defector
        # occasional reconciliation probe, most likely after ~2 rounds
        return {1: 0.35, 2: 0.50, 3: 0.15}.get(s, 0.05)

    # Case 3: deep defection spiral (D-streak >= 4).
    if opp[-1] == 'C':
        if exploited:
            return 0.02          # locked into permanent defection
        return 0.05 if refused else 0.45  # one chance to re-enter cooperation
    return 0.01 if opp_c == 0 else 0.03
