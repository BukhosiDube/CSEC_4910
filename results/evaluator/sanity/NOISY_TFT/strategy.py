def strategy(my_moves, their_moves):
    if not their_moves:
        return 0.98
    if their_moves[-1] == "C":
        return 0.93
    return 0.06
