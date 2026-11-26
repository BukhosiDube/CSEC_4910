def strategy(my_moves, their_moves):
    if not their_moves:
        return 1.0
    if their_moves[-1] == "C":
        return 0.98
    return 0.02
