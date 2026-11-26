def strategy(my_moves, their_moves):
    my, th = my_moves, their_moves
    if not th:
        return 1.0
    n = len(th)
    d = th.count("D")
    rate = d / float(n)                 # lifetime defection rate of opponent
    w = th[-8:]
    rrate = w.count("D") / float(len(w))  # recent (last 8 rounds) defection rate

    # Locked into permanent defection: a run of my own D's against an opponent
    # who has actually defected at least once.
    if len(my) >= 4 and all(m == "D" for m in my[-4:]) and d > 0:
        return 0.03

    if th[-1] == "D":
        # Retaliate (roughly tit-for-tat), but retaliate harder and forgive less
        # the more of a habitual defector the opponent is.
        return max(0.03, 0.55 - 1.2 * rate - 0.4 * rrate)

    # Opponent cooperated last round: cooperate, with trust eroded by the
    # opponent's overall and recent defection rates.
    p = 0.99 - 0.9 * rate - 0.4 * rrate
    return max(0.03, min(1.0, p))
