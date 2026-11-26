def strategy(my_moves, their_moves):
    n = len(their_moves)
    if n == 0:
        return 0.99
    last = their_moves[-1]
    if last == "D":
        return 0.04
    d = their_moves.count("D")
    if d == 0:
        return 0.98
    # trailing run of opponent C's
    s = 0
    for m in reversed(their_moves):
        if m == "C":
            s += 1
        else:
            break
    # longest run of opponent D's
    best = cur = 0
    for m in their_moves:
        if m == "D":
            cur += 1
            if cur > best:
                best = cur
        else:
            cur = 0
    # reformed chronic defector: long D streak, now cooperating again
    if best >= 10 and s >= 2:
        return 0.9
    if n < 8:
        return 0.9
    # highest cumulative defection rate the opponent has ever shown
    cnt = 0
    maxrate = 0.0
    for t in range(1, n + 1):
        if their_moves[t - 1] == "D":
            cnt += 1
        if t >= 8:
            r = cnt / t
            if r > maxrate:
                maxrate = r
    if maxrate < 0.19:
        return 0.85
    return 0.05
