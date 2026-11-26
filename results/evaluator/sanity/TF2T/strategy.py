def strategy(my_moves, their_moves):
    n = len(my_moves)
    # Unconditionally cooperate in the first two rounds
    if n < 2:
        return 1.0

    # Length of the opponent's current run of consecutive defections
    s = 0
    for m in reversed(their_moves):
        if m == "D":
            s += 1
        else:
            break

    # Continuation of a "probe": if I offered cooperation last round (after a
    # long mutual-defection phase) and the opponent is still defecting, keep
    # cooperating for one more round to complete the two-round olive branch.
    if s >= 26 and my_moves[-1] == "C" and my_moves[-2] == "D":
        return 1.0

    # Probe start: the opponent has now defected 26 times in a row.  With
    # probability 1/2, test them by cooperating for two rounds.
    if s == 26:
        return 0.5

    # Main rule: cooperate iff the opponent cooperated in at least one of the
    # last two rounds; otherwise defect.
    if "C" in their_moves[-2:]:
        return 1.0
    return 0.0
