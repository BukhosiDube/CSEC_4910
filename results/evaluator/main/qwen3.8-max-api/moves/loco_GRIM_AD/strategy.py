def strategy(my_moves, their_moves):
    n = len(their_moves)
    if n == 0:
        return 1.0

    # Check whether the opponent's cumulative cooperation rate has ever
    # dropped below 0.75 (once at least 4 rounds have been observed).
    # If so, the Player has "given up" on this opponent and defects
    # (almost) permanently.
    grudge = False
    c = 0
    for t in range(1, n + 1):
        if their_moves[t - 1] == 'C':
            c += 1
        if t >= 4 and (c / t) < 0.75:
            grudge = True
            break

    if grudge:
        # Permanent defection, with a small residual chance of cooperating.
        return 0.08

    # Otherwise the Player plays tit-for-tat: cooperate if the opponent
    # cooperated last round, defect if they defected -- with a small
    # chance of forgiving an isolated defection.
    if their_moves[-1] == 'C':
        return 0.99
    else:
        return 0.08
