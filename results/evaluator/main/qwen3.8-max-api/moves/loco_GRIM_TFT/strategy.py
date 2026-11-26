def strategy(my_moves, their_moves):
    n = len(their_moves)
    if n == 0:
        return 0.995
    d = their_moves.count("D")
    if d == 0:
        return 0.99
    q = 0.13
    survive = (1.0 - q) ** d
    first_d = their_moves.index("D")
    survive *= math.exp(-0.008 * (n - first_d))
    if their_moves[-1] == "C":
        recip = 0.93
    else:
        recip = 0.12
    grim = 0.03
    return survive * recip + (1.0 - survive) * grim
