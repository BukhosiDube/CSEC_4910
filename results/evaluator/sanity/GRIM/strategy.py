def strategy(my_moves, their_moves):
    if len(their_moves) == 0:
        return 1
    for m in their_moves:
        if m == 'D':
            return 0
    return 1
