def strategy(my_moves, their_moves):
    my = my_moves
    th = their_moves
    n = len(th)
    if n == 0:
        return 1.0
    if n == 1:
        return 1.0 if th[0] == 'C' else 0.0

    # 1. A cooperative offer made while the opponent was defecting was exploited:
    #    the Player gives up on this opponent permanently.
    for i in range(2, n):
        if my[i] == 'C' and th[i] == 'D' and th[i - 1] == 'D':
            return 0.0

    # statistics
    best = run = 0
    for i in range(n):
        if my[i] == 'C' and th[i] == 'C':
            run += 1
            if run > best:
                best = run
        else:
            run = 0
    established = best >= 10          # a solid cooperative relationship existed
    oppC = th.count('C')
    opp_rate = oppC / n
    opp_def_vs_myC = sum(1 for i in range(n) if my[i] == 'C' and th[i] == 'D')
    den = num = 0                       # opponent's response to my defections
    for i in range(1, n):
        if my[i - 1] == 'D':
            den += 1
            if th[i] == 'C':
                num += 1

    # 2. Exploitation mode: no solid cooperation was ever built, the opponent has
    #    defected on my cooperation at least once, and it keeps cooperating after
    #    my defections (does not retaliate) -> defect for good.
    if (not established and opp_def_vs_myC >= 1 and den >= 3
            and num >= 0.3 * den and opp_rate <= 0.92):
        return 0.0

    # 3. Grudge: cooperation was well established but the opponent has defected
    #    repeatedly (two non-adjacent defections in the last 10 rounds) -> defect.
    if established:
        w = th[-10:]
        dp = [i for i, c in enumerate(w) if c == 'D']
        if len(dp) >= 2 and any(dp[k + 1] - dp[k] > 1 for k in range(len(dp) - 1)):
            return 0.0

    # 4. Give up on a persistently uncooperative (mostly-defecting) opponent.
    if n >= 8 and opp_rate < 0.35:
        rec = th[-10:]
        if rec.count('C') < 0.4 * len(rec):
            reforming = (th[-1] == 'C' and n >= 2 and th[-2] == 'C')
            if not reforming:
                return 0.05 if th[-1] == 'D' else 0.35

    # 5. Base rule: tit-for-tat.
    if th[-1] == 'C':
        return 1.0

    # 6. Reconciliation attempt: opponent is defecting now but has shown some
    #    cooperation; after a defection streak of a few rounds, try C once.
    s = 0
    for c in reversed(th):
        if c == 'D':
            s += 1
        else:
            break
    if oppC >= 2 and opp_rate >= 0.2 and 2 <= s <= 8:
        return 0.5
    return 0.0
