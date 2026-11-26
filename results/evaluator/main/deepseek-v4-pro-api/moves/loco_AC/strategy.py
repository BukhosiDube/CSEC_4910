def strategy(my_moves, their_moves):
    if not their_moves:
        return 1.0
    if "D" not in their_moves:
        return 0.995
    if "C" not in their_moves:
        return 0.015
    first_c = their_moves.index("C")
    since = their_moves[first_c:]
    d = since.count("D")
    n = len(since)
    rate = (d + 1.0) / (n + 5.0)
    locked = n >= 6 and rate > 0.25
    if locked:
        return 0.04
    if their_moves[-1] == "C":
        return 0.92
    return 0.12
