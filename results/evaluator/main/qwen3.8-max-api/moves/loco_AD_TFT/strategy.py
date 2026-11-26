def strategy(my_moves, their_moves):
    n = len(their_moves)
    if n == 0:
        return 1.0
    d_total = their_moves.count('D')
    if d_total == 0:
        # opponent has never defected: near-certain cooperation
        return 0.99
    # recent cooperation rate of the opponent (last ~10 rounds)
    w = their_moves[-10:]
    c_recent = w.count('C') / float(len(w))
    # base willingness to cooperate tracks opponent's recent behaviour
    p = 0.95 * (c_recent ** 1.5)
    # a mild grudge that grows with the opponent's total defections
    p -= 0.008 * d_total
    # patience slowly erodes over the game once betrayed
    p -= 0.002 * n
    # sharp drop right after a fresh opponent defection (short punishment)
    if their_moves[-1] == 'D':
        p *= 0.5
    m = len(my_moves)
    # the player's own defection streaks tend to persist
    if m >= 3 and my_moves[-1] == 'D' and my_moves[-2] == 'D' and my_moves[-3] == 'D':
        p *= 0.35
    # long defection runs are essentially absorbing (permanent D)
    if m >= 12 and all(x == 'D' for x in my_moves[-12:]):
        return 0.03
    if p < 0.02:
        p = 0.02
    if p > 0.95:
        p = 0.95
    return p
