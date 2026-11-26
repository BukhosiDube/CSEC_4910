def strategy(my_moves, their_moves):
    n = len(their_moves)
    if n == 0:
        return 1.0
    their = their_moves
    mine = my_moves

    # Opponent has never defected: keep cooperating.
    if "D" not in their:
        return 1.0

    # Opponent has never cooperated (pure defector):
    # defect throughout, with a single reconciliation test at round 27.
    if "C" not in their:
        return 0.35 if n == 26 else 0.0

    # Sustained cooperation: both cooperated last round -> keep cooperating.
    if mine and mine[-1] == "C" and their[-1] == "C":
        return 0.97

    # Fresh betrayal from full trust (Player has never defected, opponent just defected):
    # punish with defection.
    if "D" not in mine and their[-1] == "D":
        return 0.02

    # Player's last move was C but opponent defected on the attempt.
    if mine and mine[-1] == "C":
        k = 0
        for m in reversed(mine):
            if m == "C":
                k += 1
            else:
                break
        if k >= 3:
            return 0.05
        if k == 2:
            return 0.3
        return 0.4

    # Player's last move was D: propensity to make a reconciliation attempt,
    # higher the more recently the opponent showed cooperation,
    # reduced by previously failed attempts.
    last_c = n - 1 - their[::-1].index("C")
    since = n - 1 - last_c  # rounds since opponent's last C

    if since == 0:
        base = 0.45
    elif since == 1:
        base = 0.35
    elif since <= 3:
        base = 0.3
    elif since <= 8:
        base = 0.15
    else:
        base = 0.05

    # count failed tests: Player played C after already being in defect mode,
    # and opponent answered with D
    fails = 0
    for i in range(2, n):
        if mine[i] == "C" and mine[i - 1] == "D" and their[i] == "D":
            fails += 1
    if fails >= 1:
        base *= 0.5
    if fails >= 2:
        base *= 0.5
    return base
