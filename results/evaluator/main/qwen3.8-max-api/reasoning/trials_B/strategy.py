def strategy(my_moves, their_moves):
    n = len(my_moves)
    if n == 0:
        return 1.0

    my = my_moves
    th = their_moves

    # times the Player cooperated and was exploited (payoff 0)
    exploited = 0
    for m, o in zip(my, th):
        if m == 'C' and o == 'D':
            exploited += 1

    # times the Player defected while the opponent still cooperated (pushover signal)
    coop_despite_defect = 0
    for m, o in zip(my, th):
        if m == 'D' and o == 'C':
            coop_despite_defect += 1

    # trailing streaks
    opp_d_streak = 0
    for o in reversed(th):
        if o == 'D':
            opp_d_streak += 1
        else:
            break

    my_d_streak = 0
    for m in reversed(my):
        if m == 'D':
            my_d_streak += 1
        else:
            break

    coop_rate = sum(1 for o in th if o == 'C') / float(n)

    if my[-1] == 'C':
        if th[-1] == 'C':
            # stable mutual cooperation: keep cooperating
            return 1.0
        # opponent just defected on my cooperation: retaliate
        # (small chance of one-time early-game tolerance)
        if n <= 3 and exploited == 1:
            return 0.3
        return 0.0
    else:
        # Player defected last round
        if coop_despite_defect >= 2:
            # opponent cooperates regardless of my defection -> exploit
            return 0.0
        if my_d_streak > 20:
            # too deep in a defection lock-in to reach out
            return 0.0
        if th[-1] == 'C':
            # opponent just cooperated: consider restoring cooperation
            if exploited == 0:
                return 1.0
            if exploited == 1:
                return 0.85
            if exploited == 2:
                return 0.4
            if exploited == 3:
                return 0.1
            return 0.0
        else:
            # opponent still defecting: olive branch only if opponent is
            # fundamentally cooperative and the streak isn't too long
            if coop_rate >= 0.5 and opp_d_streak <= 10 and exploited <= 2:
                if exploited <= 1:
                    return 0.5
                return 0.15
            return 0.0
