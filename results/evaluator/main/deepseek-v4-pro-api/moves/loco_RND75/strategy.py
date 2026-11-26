def strategy(my_moves, their_moves):
    if not their_moves:
        return 0.995
    th = their_moves
    my = my_moves
    n = len(th)
    last = th[-1]
    opp_c = th.count('C')
    # times my cooperation was exploited (I played C, they played D)
    exploits = sum(1 for m, o in zip(my, th) if m == 'C' and o == 'D')
    # opponent's consecutive D-run immediately before their last move
    run = 0
    for o in reversed(th[:-1]):
        if o == 'D':
            run += 1
        else:
            break
    # my current consecutive D-run (grudge momentum)
    myrun = 0
    for m in reversed(my):
        if m == 'D':
            myrun += 1
        else:
            break
    if last == 'C':
        if opp_c == n:
            # opponent has never defected: keep cooperating
            return 0.99
        if run >= 15 and opp_c <= 2 and exploits <= 2:
            # opponent was purely hostile for a long time and has just
            # offered cooperation: accept the regime change
            return 0.9
        p = 0.95 - 0.15 * exploits
        p *= 0.7 ** myrun
        if p < 0.02:
            p = 0.02
        if p > 0.95:
            p = 0.95
        return p
    else:
        if opp_c == 0:
            # opponent has never cooperated: defect forever
            return 0.0
        rate = opp_c / float(n)
        if rate >= 0.7 and exploits <= 1:
            # a mostly-cooperative partner just lapsed: soon make a
            # reconciliation attempt
            return 0.3
        if exploits >= 2:
            return 0.02
        return 0.03
