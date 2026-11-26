def strategy(my_moves, their_moves):
    n = len(their_moves)
    if n == 0:
        return 1.0

    # --- detect the permanent-defection ("locked") state ---
    locked = False

    # (a) the opponent showed hostility right away:
    #     its first defection came in round 1 or round 2
    first_d = their_moves.index("D") if "D" in their_moves else -1
    if 0 <= first_d <= 1:
        locked = True

    # (b) heavy defection during the opening ten rounds
    #     (5 or more D's in the first 10 rounds)
    if n >= 10 and their_moves[:10].count("D") >= 5:
        locked = True

    # (c) sustained heavy defection recently:
    #     5 or more D's in the opponent's last 10 moves
    if their_moves[-10:].count("D") >= 5:
        locked = True

    # (d) if the Player's own recent history is one long run of D's,
    #     the locked state has evidently already been entered
    if n >= 12 and all(m == "D" for m in my_moves[-12:]):
        locked = True

    if locked:
        # permanent defection, with only occasional cooperative probes
        return 0.08

    # --- otherwise: noisy tit-for-tat ---
    # cooperate after the opponent cooperated, defect after it defected,
    # with a small amount of error on each side
    if their_moves[-1] == "C":
        return 0.93
    else:
        return 0.12
