def strategy(my_moves, their_moves):
    my = list(my_moves)
    th = list(their_moves)
    n = len(th)
    if n == 0 or "D" not in th:
        return 1.0

    first_d = th.index("D")

    # Rounds where the Player cooperated and was defected on ("burns").
    burns = [i for i in range(n) if my[i] == "C" and th[i] == "D"]

    permanent = False
    if first_d == 0:
        # Defected on in the very first round: never trust again.
        permanent = True
    elif first_d == 1 and "D" in th[2:7]:
        # Early round-2 defection quickly followed by another one.
        permanent = True
    elif n >= 10 and th.count("C") < 0.65 * n:
        # Overall too uncooperative / erratic.
        permanent = True
    else:
        dpos = [i for i in range(min(n, 10)) if th[i] == "D"]
        if len(dpos) >= 2 and dpos[0] >= 2 and (dpos[1] - dpos[0]) in (2, 3):
            # Two closely spaced (but not consecutive) defections early on.
            permanent = True
        elif len(burns) >= 2 and any(
                burns[i + 1] - burns[i] <= 2 for i in range(len(burns) - 1)):
            # Exploited the Player's cooperation twice in quick succession.
            permanent = True

    if permanent:
        # Rare forgiveness probe: the opponent cooperates immediately after a
        # long streak of defections (at most a couple of probes per game).
        probes = sum(1 for i in range(5, n)
                     if my[i] == "C" and th[i - 1] == "C"
                     and th[i - 5:i - 1] == ["D", "D", "D", "D"])
        if (n >= 5 and th[-1] == "C"
                and th[n - 5:n - 1] == ["D", "D", "D", "D"]
                and probes < 2):
            return 1.0
        return 0.0

    # Trust mode: tit-for-tat with a bit of leniency.
    k = 0
    while k < n and th[n - 1 - k] == "D":
        k += 1
    if k >= 3:
        # Sustained defection burst: defect until they cooperate again.
        return 0.0
    if k == 2:
        prior = th[:n - 2]
        if (len(prior) >= 10 and prior[-10:] == ["C"] * 10
                and "DD" not in "".join(prior)):
            # First two-round lapse after a long clean stretch: forgive once.
            return 1.0
        return 0.0
    if th[-1] == "D":
        # Retaliate once for an isolated defection.
        return 0.0
    return 1.0
