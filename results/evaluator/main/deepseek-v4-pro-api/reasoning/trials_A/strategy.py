def strategy(my_moves, their_moves):
    my = my_moves
    th = their_moves
    n = len(my)
    if n == 0:
        return 1.0

    # length of my current trailing defection streak
    d_streak = 0
    for m in reversed(my):
        if m == 'D':
            d_streak += 1
        else:
            break

    w = min(n, 15)
    my_d_rate = my[-w:].count('D') / float(w)
    opp_c_rate = th.count('C') / float(n)

    # "Pushover" phase: I have been defecting persistently and the opponent
    # still cooperates reasonably often (does not punish defection).
    # The Player keeps defecting against such opponents.
    if my_d_rate >= 0.7 and opp_c_rate >= 0.4 and d_streak >= 2:
        return 0.0

    if th[-1] == 'C':
        if my[-1] == 'C':
            # mutual cooperation: keep cooperating
            return 1.0
        # I defected last round, opponent cooperated
        c_streak = 0
        for m in reversed(th):
            if m == 'C':
                c_streak += 1
            else:
                break
        if c_streak >= 2:
            # opponent is cooperating again: reciprocate / restart cooperation
            return 1.0
        # isolated opponent C after a long defection streak: regime-change signal,
        # try to restart cooperation
        k = 0
        for m in reversed(th[:-1]):
            if m == 'D':
                k += 1
            else:
                break
        if k >= 5:
            return 1.0
        # single retaliatory defection against a mostly reliable cooperator:
        # return to cooperation
        if d_streak == 1:
            w2 = min(n, 10)
            if th[-w2:].count('D') <= 2:
                return 1.0
        # very cooperative opponent and only a brief lapse by me: cooperate
        if opp_c_rate >= 0.8 and d_streak <= 2:
            return 1.0
        # short mutual-defection spell with an isolated opponent C:
        # sometimes the Player tries to restart cooperation here
        if 2 <= d_streak <= 4 and opp_c_rate >= 0.2 and k <= 4:
            return 0.5
        return 0.0
    else:
        # opponent defected last round
        if my[-1] == 'C':
            # my cooperation was just exploited: retaliate
            return 0.0
        # mutual defection phase
        j = n - 1
        while j >= 0 and th[j] == 'D':
            j -= 1
        if j < 0:
            return 0.0
        gap = n - 1 - j  # rounds since opponent last cooperated
        if gap > 4:
            return 0.0
        c_streak = 0
        while j - c_streak >= 0 and th[j - c_streak] == 'C':
            c_streak += 1
        if c_streak >= 5:
            # opponent was a long-run cooperator who recently defected:
            # attempt to restore cooperation
            return 1.0
        # brief mutual defection right after some opponent cooperation:
        # mixed behaviour (sometimes restarts)
        if gap <= 2 and d_streak <= 2:
            return 0.5
        return 0.0
