def strategy(my_moves, their_moves):
    my = list(my_moves)
    th = list(their_moves)
    n = len(my)

    # Round 1: always cooperate.
    if n == 0:
        return 1.0

    # Opponent has never defected: keep cooperating.
    if "D" not in th:
        return 1.0

    # Opponent betrayed within the first two rounds -> permanent grudge mode.
    early = th.index("D") <= 1

    # A 'burn': the Player returned to cooperation after defecting and got exploited.
    burns = sum(1 for t in range(1, n)
                if my[t] == "C" and my[t - 1] == "D" and th[t] == "D")

    # Number of times the Player has probed (cooperated right after defecting).
    probes = sum(1 for t in range(1, n)
                 if my[t] == "C" and my[t - 1] == "D")
    probed = probes > 0

    # How often the opponent defected right after the Player defected
    # (a measure of a retaliatory / non-exploitable opponent).
    dad = sum(1 for t in range(1, n)
              if my[t - 1] == "D" and th[t] == "D")

    if th[-1] == "C":
        if my[-1] == "C":
            # Mutual cooperation: keep cooperating.
            return 1.0
        if early:
            # Grudge mode: one 50/50 probe the first time they show cooperation,
            # otherwise stay defection.
            return 0.5 if not probed else 0.05
        # Forgiving tit-for-tat vs exploitation.
        if dad >= 3:
            # Opponent retaliates to my defections: exploit / stay defensive.
            return 0.08
        if burns >= 1:
            # A probe was burned before: mostly defect, small chance to re-try.
            return 0.2
        # Opponent cooperates and isn't retaliatory: return to cooperation.
        return 0.9
    else:
        if my[-1] == "C":
            # Cooperation just broken: retaliate (rarely forgive immediately).
            return 0.15
        # Mutual defection: measure the current mutual-D streak.
        m = 0
        i = n - 1
        while i >= 0 and my[i] == "D" and th[i] == "D":
            m += 1
            i -= 1
        if early:
            # Grudge mode: no self-initiated probes.
            return 0.02
        if burns == 0:
            # Fresh mutual defection: try a probe after a short deadlock.
            return 0.5 if 1 <= m <= 5 else 0.1
        # Burned before: mostly defect, but one possible later retry
        # after a long deadlock.
        if m >= 8 and probes <= 1:
            return 0.4
        return 0.02
