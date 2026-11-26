def strategy(my_moves, their_moves):
    if not their_moves:
        return 1.0
    their = their_moves
    d_total = their.count('D')
    # length of opponent's current run of consecutive cooperations
    streak = 0
    for x in reversed(their):
        if x == 'C':
            streak += 1
        else:
            break
    # Defect right after an opponent defection (punishment).
    if their[-1] == 'D':
        return 0.03
    # Opponent cooperated last round.
    if d_total == 0:
        # never defected: cooperate (as in the all-cooperate games)
        return 0.98
    if d_total <= 4:
        # early / trusting phase: tit-for-tat style forgiveness
        return 0.95
    # distrustful phase: sporadic cooperation is not enough;
    # resume cooperation only after a sustained clean run
    if streak >= 5:
        return 0.9
    return 0.05
