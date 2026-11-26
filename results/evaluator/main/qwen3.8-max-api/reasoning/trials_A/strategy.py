def strategy(my_moves, their_moves):
    n = len(their_moves)
    if n == 0:
        return 1.0
    if "D" not in their_moves:
        return 1.0

    first_d = their_moves.index("D")
    coop_before = first_d  # rounds of mutual cooperation before first betrayal
    last_my = my_moves[-1]
    last_opp = their_moves[-1]
    opp_defections = their_moves.count("D")

    # trailing streak: my D against their C
    streak_dc = 0
    i = n - 1
    while i >= 0 and my_moves[i] == "D" and their_moves[i] == "C":
        streak_dc += 1
        i -= 1

    # trailing streak: mutual defection
    streak_dd = 0
    i = n - 1
    while i >= 0 and my_moves[i] == "D" and their_moves[i] == "D":
        streak_dd += 1
        i -= 1

    # trailing streak of opponent defections
    streak_od = 0
    for o in reversed(their_moves):
        if o == "D":
            streak_od += 1
        else:
            break

    # last round of mutual cooperation
    last_mutual = -1
    for i in range(n):
        if my_moves[i] == "C" and their_moves[i] == "C":
            last_mutual = i

    # was a forgiveness probe (my C after my own D) met with defection since then?
    burned = False
    for i in range(max(last_mutual + 1, 1), n):
        if my_moves[i] == "C" and my_moves[i - 1] == "D" and their_moves[i] == "D":
            burned = True

    # opponent looks like a chronic/persistent defector worth exploiting
    exploit_opp = opp_defections >= 4 or (opp_defections >= 3 and n >= 25)

    if last_my == "C":
        if last_opp == "C":
            return 1.0  # keep mutual cooperation
        return 0.0      # retaliate against defection

    # last_my == "D"
    if last_opp == "C":
        if streak_dc >= 2:
            # opponent cooperates while I defect: locked into exploitation
            return 0.0
        if coop_before >= 3:
            # betrayal after an established relationship: try to restore cooperation
            if exploit_opp:
                return 0.0
            return 1.0
        # opponent defected before cooperation formed:
        # occasionally probe cooperation, unless a probe was already burned
        if burned:
            return 0.0
        return 0.35

    # mutual defection
    if streak_od == 1 and coop_before >= 3 and not exploit_opp:
        # possibly a one-round blip from an otherwise cooperative opponent
        window = their_moves[max(0, n - 4):n - 1]
        if "C" in window:
            return 0.6
    if coop_before >= 3:
        # persistent betrayal after cooperation: brief forgiveness window
        if streak_od >= 2 and streak_dd <= 3 and not burned:
            return 0.85
        if streak_dd in (4, 5):
            return 0.3
        # rare later retry at re-establishing cooperation
        if streak_dd >= 10 and streak_dd % 6 == 0:
            return 0.08
        return 0.02
    else:
        # defected from the start: almost never cooperate again
        if streak_dd in (24, 25, 26):
            return 0.08
        return 0.02
