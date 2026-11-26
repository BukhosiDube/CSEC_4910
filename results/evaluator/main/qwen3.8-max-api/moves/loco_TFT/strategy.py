def strategy(my_moves, their_moves):
    n = len(their_moves)
    if n == 0:
        # always opens with C
        return 0.995
    d = their_moves.count("D")
    if d == 0:
        # opponent has been spotless so far: keep cooperating
        return 0.99
    c = (n - d) / float(n)  # opponent's overall cooperation rate
    # "locked" = the player has been defecting for a long stretch,
    # which in the data turns into near-permanent defection
    locked = n >= 5 and all(m == "D" for m in my_moves[-5:])
    if their_moves[-1] == "D":
        # just defected on: punish; a bit of forgiveness if the opponent
        # has historically been mostly cooperative
        p = 0.35 * c * c
        if locked:
            p *= 0.3
        return max(0.01, p)
    # opponent cooperated last round
    if locked:
        # rare cooperative "probes" scaled by how cooperative the opponent was
        return max(0.01, 0.06 * c)
    if my_moves[-1] == "C":
        # mutual cooperation last round: keep cooperating
        return 0.95
    # the player defected last round (punishment) but the opponent
    # cooperated: return to cooperation with moderate probability
    return 0.30
