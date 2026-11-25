def strategy(my_moves, their_moves):
    if len(their_moves) == 0:
        # The Player almost always opens with C
        return 0.98
    if their_moves[-1] == 'C':
        # Cooperate after opponent's C, with a small chance of an erroneous defection
        return 0.96
    else:
        # Defect after opponent's D, with a small chance of an erroneous / probing cooperation
        return 0.06
