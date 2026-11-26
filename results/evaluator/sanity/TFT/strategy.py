def strategy(my_moves, their_moves):
    if not their_moves:
        return 1.0
    return 1.0 if their_moves[-1] == "C" else 0.0
