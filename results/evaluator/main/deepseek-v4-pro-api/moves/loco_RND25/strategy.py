def strategy(my_moves, their_moves):
    eps = 0.08
    if not their_moves:
        return 1.0 - eps
    base = 1.0 if their_moves[-1] == "C" else 0.0
    return base * (1.0 - eps) + (1.0 - base) * eps
