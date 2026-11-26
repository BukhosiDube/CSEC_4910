def strategy(my_moves, their_moves):
    n = len(their_moves)
    if n == 0:
        return 1.0
    d = their_moves.count("D")
    if d == 0:
        # opponent has never defected: keep cooperating
        return 1.0
    c = their_moves.count("C")
    if c == 0:
        # opponent has only defected: defect
        return 0.0
    last = their_moves[-1]
    rate = d / float(n)
    if rate > 0.5:
        # "mean" opponent: best-respond to its last move, but stay responsive.
        # A sustained run of opponent cooperation can pull the Player back to C.
        if last == "C":
            if my_moves and my_moves[-1] == "C":
                return 0.9  # mutual cooperation last round: keep it up
            k = 0
            for m in reversed(their_moves):
                if m == "C":
                    k += 1
                else:
                    break
            return min(0.9, 0.25 + 0.15 * k)
        else:
            return 0.02
    else:
        # "unreliable" opponent (defects occasionally while mostly cooperating):
        # forgiving tit-for-tat, but each defection risks a permanent give-up.
        s = math.exp(-0.18 * d)  # probability the Player has not given up
        if last == "C":
            tft = 0.95 if (my_moves and my_moves[-1] == "C") else 0.85
        else:
            tft = 0.08
        return s * tft + (1.0 - s) * 0.05
