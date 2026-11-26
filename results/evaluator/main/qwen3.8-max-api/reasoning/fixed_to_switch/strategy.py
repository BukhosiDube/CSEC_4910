def strategy(my_moves, their_moves):
    n = len(my_moves)
    if n == 0:
        return 1.0
    my = my_moves
    th = their_moves

    # Opponent has never defected: keep cooperating (mutual cooperation is valuable
    # with an unknown horizon).
    if "D" not in th:
        return 1.0

    # Opponent defected on round 1 (exploited the Player's initial cooperation):
    # trust is permanently broken - defect from then on (only rare probes if the
    # opponent turned out to be mostly cooperative).
    if th[0] == "D":
        coop = th.count("C") / n
        if coop >= 0.55 and th[-1] == "C":
            return 0.15
        return 0.0

    # --- statistics ---
    idxC = [i for i in range(n) if my[i] == "C"]
    # how reliably the opponent cooperated when the Player cooperated (reciprocation)
    pC = (sum(1 for i in idxC if th[i] == "C") / len(idxC)) if idxC else 0.0
    coop_rate = th.count("C") / n

    # sticky "exploit" mode: the Player once defected twice in a row and the
    # opponent cooperated through both - i.e. the opponent does not punish
    # defection, so defecting is safe and profitable.
    exploit = any(my[i-1] == "D" and my[i] == "D" and th[i-1] == "C" and th[i] == "C"
                  for i in range(1, n))

    # recent evidence of unpunished defection: (my D, their C) in the last 3 rounds
    w = min(n, 3)
    d_opp_c = sum(1 for i in range(n - w, n) if my[i] == "D" and th[i] == "C")

    last, my_last = th[-1], my[-1]

    if last == "D":
        # mutual defection last round: try to restore cooperation only if the
        # opponent is genuinely cooperative overall and reciprocates
        if (my_last == "D" and not exploit and coop_rate >= 0.6 and pC >= 0.75):
            return 1.0
        # otherwise retaliate / defend
        return 0.0

    # opponent cooperated last round
    if my_last == "C":
        return 1.0

    # Player defected last round, opponent cooperated
    if exploit or d_opp_c >= 2:
        return 0.0          # opponent tolerates defection: keep defecting
    if n >= 2 and my[-2] == "D" and th[-2] == "D" and coop_rate >= 0.5:
        return 1.0          # opponent re-offered cooperation after mutual defection
    if pC >= 0.8:
        return 1.0          # opponent reliably reciprocates cooperation: forgive
    return 0.0
