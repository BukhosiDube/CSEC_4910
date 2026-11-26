def strategy(my_moves, their_moves):
    my = my_moves
    th = their_moves
    n = len(th)
    if n == 0:
        return 1.0

    def mutual_d_streak():
        s = 0
        for i in range(n - 1, -1, -1):
            if my[i] == 'D' and th[i] == 'D':
                s += 1
            else:
                break
        return s

    def prior_mutual_c_streak(before):
        c = 0
        for i in range(before - 1, -1, -1):
            if my[i] == 'C' and th[i] == 'C':
                c += 1
            else:
                break
        return c

    def failed_peacemaking_attempts(start):
        # times I cooperated into a defection recently
        return sum(1 for i in range(start, n) if my[i] == 'C' and th[i] == 'D')

    def looks_tit_for_tat():
        if n < 2:
            return False
        k = min(3, n - 1)
        return all(th[i] == my[i - 1] for i in range(n - k, n))

    if th[-1] == 'D':
        s = mutual_d_streak()
        if 1 <= s <= 3:
            c = prior_mutual_c_streak(n - s)
            if c >= 8:
                fails = failed_peacemaking_attempts(n - s - c)
                if fails < 2:
                    return 1.0
        return 0.0

    # opponent cooperated last round
    # long opponent-defection streak just broken: test cooperation
    d = 0
    for i in range(n - 2, -1, -1):
        if th[i] == 'D':
            d += 1
        else:
            break
    if d >= 5:
        return 1.0

    # opponent looks like tit-for-tat and I cooperated last: keep cooperating
    if looks_tit_for_tat() and my[-1] == 'C':
        return 1.0

    forgave = sum(1 for i in range(1, n) if my[i - 1] == 'D' and th[i] == 'C')
    rate = th.count('C') / float(n)
    if rate >= 0.6 and forgave < 3:
        return 1.0
    return 0.0
