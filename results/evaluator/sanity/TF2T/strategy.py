def strategy(my_moves, their_moves):
    # Tit-for-two-tats: cooperate unless the opponent defected in both
    # of the last two rounds. Start by cooperating.
    if len(their_moves) < 2:
        return 1.0
    if their_moves[-1] == 'D' and their_moves[-2] == 'D':
        return 0.0
    return 1.0
