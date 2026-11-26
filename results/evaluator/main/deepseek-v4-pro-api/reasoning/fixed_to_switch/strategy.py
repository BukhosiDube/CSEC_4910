def strategy(my_moves, their_moves):
    my = my_moves
    opp = their_moves
    n = len(opp)
    if n == 0:
        return 1.0

    c_rate = opp.count("C") / n

    # count how often the opponent forgave (played C after/while I played D)
    # vs punished (played D while I played D)
    unpu = 0  # my D met with opponent C
    pun = 0   # my D met with opponent D
    for a, b in zip(my, opp):
        if a == "D":
            if b == "C":
                unpu += 1
            else:
                pun += 1

    # 1) Opponent is broadly uncooperative -> permanent defection
    if n >= 6 and c_rate < 0.7:
        return 0.05

    # 2) Learned the opponent does not punish defection -> lock into defection
    if unpu >= 3 and (pun == 0 or unpu >= 3 * pun):
        return 0.05

    # 3) Very cooperative, never-punishing opponent -> tempted to exploit
    if c_rate >= 0.85 and unpu >= 1 and pun == 0:
        return 0.3

    # 4) Retaliate against a defection in the previous round
    if opp[-1] == "D":
        return 0.15

    # 5) Opponent cooperated after my defection -> return to cooperation
    if my and my[-1] == "D":
        return 0.65

    # 6) Stable mutual cooperation
    return 0.97
