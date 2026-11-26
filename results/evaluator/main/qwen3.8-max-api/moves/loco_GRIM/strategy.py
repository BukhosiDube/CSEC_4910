def strategy(my_moves, their_moves):
    if not their_moves:
        return 0.98
    defections = their_moves.count("D")
    if their_moves[0] == "D":
        return 0.02
    if defections == 0:
        return 0.98
    if defections <= 2:
        return 0.9
    return 0.02
