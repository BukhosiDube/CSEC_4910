def strategy(my_moves, their_moves):
    n = len(my_moves)
    if n == 0:
        return 1.0

    coop = their_moves.count('C') / n

    # length of the current run of mutual defection
    run_dd = 0
    for i in range(n - 1, -1, -1):
        if my_moves[i] == 'D' and their_moves[i] == 'D':
            run_dd += 1
        else:
            break

    # length of my current run of defections
    my_d_streak = 0
    for i in range(n - 1, -1, -1):
        if my_moves[i] == 'D':
            my_d_streak += 1
        else:
            break

    # has a previous attempt to make peace from a defection phase been met with defection?
    failed_peace = any(
        my_moves[i] == 'C' and my_moves[i - 1] == 'D' and their_moves[i] == 'D'
        for i in range(1, n)
    )

    if their_moves[-1] == 'D':
        if my_moves[-1] == 'C':
            # I cooperated and was defected on: retaliate
            return 0.05
        # mutual defection
        if coop >= 0.4 and not failed_peace and run_dd >= 1:
            # opponent was cooperative earlier; try one cooperative gesture
            return 0.5
        return 0.0
    else:
        # opponent cooperated last round
        if my_moves[-1] == 'C':
            return 0.95
        # I defected last round
        if my_d_streak >= 2 and coop >= 0.3:
            # opponent keeps cooperating despite my repeated defection: exploit
            return 0.15
        # first defection (e.g. retaliation) met with opponent cooperation: forgive
        return 0.85
