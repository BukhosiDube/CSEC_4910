def strategy(my_moves, their_moves):
    n = len(their_moves)
    if n == 0:
        return 1.0
    my = my_moves
    their = their_moves

    # Grim self-lock: after 4 consecutive own defections the Player essentially
    # defects forever, with a small residual chance of cooperating that scales
    # with the opponent's overall cooperation rate.
    if len(my) >= 4 and all(m == 'D' for m in my[-4:]):
        c = their.count('C')
        return 0.015 + 0.06 * (c / n)

    last = their[-1]
    prev = their[-2] if n >= 2 else 'C'
    mylast = my[-1] if my else 'C'

    if last == 'D':
        # Fresh defection by opponent: retaliate almost surely
        return 0.04 if prev == 'D' else 0.06

    if prev == 'D':
        # Opponent defected one round ago but cooperated last round:
        # retaliation often lasts a second round (more likely if the Player
        # also defected last round).
        return 0.25 if mylast == 'D' else 0.35

    # Opponent cooperated in each of the last two rounds.
    if mylast == 'D':
        # own defection has some inertia, but forgiveness is common
        return 0.5
    # clean history: cooperate almost surely, slightly less if the opponent
    # has defected within the last 10 rounds (residual distrust)
    d10 = their[-10:].count('D')
    return max(0.6, 0.998 - 0.07 * d10)
