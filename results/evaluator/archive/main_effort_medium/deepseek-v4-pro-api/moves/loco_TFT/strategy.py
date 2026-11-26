def strategy(my_moves, their_moves):
    if not their_moves:
        return 0.99
    d = their_moves.count("D")
    c_streak = 0
    for m in reversed(their_moves):
        if m == "C":
            c_streak += 1
        else:
            break
    d_streak = 0
    for m in reversed(their_moves):
        if m == "D":
            d_streak += 1
        else:
            break
    suckered = 0
    for a, b in zip(my_moves, their_moves):
        if a == "C" and b == "D":
            suckered += 1
    if d == 0:
        return 0.998
    if their_moves[-1] == "D":
        if d_streak == 1:
            return 0.12
        if d_streak == 2:
            return 0.06
        return 0.03
    if d >= 8 and c_streak >= 5:
        return 0.85
    if d >= 8:
        return 0.05
    table = {0: 0.9, 1: 0.75, 2: 0.4, 3: 0.22, 4: 0.12}
    p = table.get(suckered, 0.06)
    if d >= 5:
        p *= 0.7
    return p
