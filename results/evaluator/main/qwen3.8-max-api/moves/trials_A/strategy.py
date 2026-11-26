def strategy(my_moves, their_moves):
    n = len(their_moves)
    if n == 0:
        return 1.0

    # times the Player cooperated while the Opponent defected ("exploited")
    suckers = 0
    for m, t in zip(my_moves, their_moves):
        if m == 'C' and t == 'D':
            suckers += 1

    opp_ever_defected = any(t == 'D' for t in their_moves)

    if their_moves[-1] == 'D':
        # Tit-for-tat retaliation: almost surely defect, but leave a small
        # chance of a "forgiveness probe" that shrinks as trust erodes.
        return 0.03 * (0.75 ** suckers)
    else:
        # Opponent cooperated last round: base rule is to cooperate (TFT),
        # but willingness to cooperate decays with the number of times
        # the Player has been exploited.
        if suckers == 0:
            return 1.0 if not opp_ever_defected else 0.97
        p = 0.93 * (0.5 ** (suckers - 1))
        if p < 0.02:
            p = 0.02
        return p
