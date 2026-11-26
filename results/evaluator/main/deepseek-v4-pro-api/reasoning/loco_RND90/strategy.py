def strategy(my_moves, their_moves):
    n = len(my_moves)
    if n == 0:
        return 1.0
    me = list(my_moves)
    op = list(their_moves)

    # longest run of mutual cooperation so far
    best = cur = 0
    for a, b in zip(me, op):
        if a == "C" and b == "C":
            cur += 1
            if cur > best:
                best = cur
        else:
            cur = 0
    trusted = best >= 5          # an established cooperative relationship existed
    mutual_c_ever = best >= 1    # we cooperated together at least once

    # rounds where I defected while they cooperated (I collected the 5 payoff)
    exploitations = sum(1 for a, b in zip(me, op) if a == "D" and b == "C")

    # evidence that the opponent punishes my unprovoked defections:
    # I defected right after a mutual-C round and they defected the following round
    punished = False
    for i in range(1, n - 1):
        if me[i] == "D" and me[i-1] == "C" and op[i-1] == "C" and op[i+1] == "D":
            punished = True

    # once I have repeatedly exploited their cooperation (3+ times) and they
    # never punished an unprovoked defection of mine, I defect for good
    blocked = exploitations >= 3 and not punished

    last_me = me[-1]
    last_op = op[-1]

    # length of opponent's D-run immediately preceding their current C-run
    j = n - 1
    while j >= 0 and op[j] == "C":
        j -= 1
    k = j
    while k >= 0 and op[k] == "D":
        k -= 1
    s = j - k

    if last_op == "C":
        if blocked:
            return 0.0
        if last_me == "C":
            return 1.0                      # sustain mutual cooperation
        if n >= 2 and me[-2] == "C" and op[-2] == "D":
            return 1.0                      # retry right after a rejected peace offer
        if s >= 5:
            return 0.85                     # peace offer after a long defection streak
        if mutual_c_ever:
            if s == 1:
                return 0.75                 # forgive a brief lapse
            if s == 2:
                return 0.4
            if s == 3:
                return 0.9
            if s == 0:
                return 0.5
            return 0.0
        if s <= 1:
            return 0.65                     # reciprocate an immediate return to C
        return 0.0
    else:
        # opponent defected last round
        if last_me == "C":
            if n >= 2 and me[-2] == "D":
                return 0.45                 # my offer was just rejected; may persist a bit
            return 0.0                      # retaliate (tit-for-tat)
        # mutual defection
        m = 0
        i = n - 1
        while i >= 0 and me[i] == "D" and op[i] == "D":
            m += 1
            i -= 1
        if trusted and 1 <= m <= 3:
            # after a betrayal of an established relationship, try one peace offer
            start = n - 1
            while start >= 0 and op[start] == "D":
                start -= 1
            offered = any(me[t] == "C" for t in range(start + 2, n))
            if not offered:
                return 0.5
        return 0.0
