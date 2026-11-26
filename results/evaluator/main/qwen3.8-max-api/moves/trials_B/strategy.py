def strategy(my_moves, their_moves):
    if not their_moves:
        return 1.0
    n = len(their_moves)
    # Opponent has never defected: keep cooperating (almost surely)
    if "D" not in their_moves:
        return 0.998
    # Opponent's overall cooperation rate (lightly smoothed toward cooperation)
    c = their_moves.count("C")
    c_rate = (c + 2.0) / (n + 2.0)
    # Tit-for-tat base with noise
    last = their_moves[-1]
    p = 0.90 if last == "C" else 0.15
    # Willingness to cooperate scales with how cooperative the opponent has been overall
    p *= c_rate
    # The player's own defection streaks are sticky: long runs of D tend to persist
    streak = 0
    for m in reversed(my_moves):
        if m == "D":
            streak += 1
        else:
            break
    if streak:
        p *= 0.78 ** streak
    if p < 0.0:
        p = 0.0
    if p > 1.0:
        p = 1.0
    return p
