def strategy(my_moves, their_moves):
    n = len(their_moves)
    if n == 0:
        return 0.998
    if "D" not in their_moves:
        return 0.998
    bitterness = 0
    run = 0
    for m in my_moves:
        run = run + 1 if m == "D" else 0
        if run > bitterness:
            bitterness = run
    streak = 0
    for m in reversed(my_moves):
        if m == "D":
            streak += 1
        else:
            break
    c_rate = their_moves.count("C") / float(n)
    if streak >= 1 and n >= 26 and (n % 25) == 1:
        return 0.55
    if their_moves[-1] == "D":
        return 0.05
    if not my_moves or my_moves[-1] == "C":
        recent = their_moves[-5:]
        if all(x == "C" for x in recent):
            p = 0.95
        else:
            p = 0.75
        if bitterness >= 5:
            p = 0.5 * p + 0.175
        return p
    if c_rate < 0.6:
        return 0.7
    if streak == 1 and bitterness < 4:
        return 0.6
    return 0.18
