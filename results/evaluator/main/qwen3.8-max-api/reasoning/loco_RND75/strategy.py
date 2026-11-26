def strategy(my_moves, their_moves):
    my, th = list(my_moves), list(their_moves)
    n = len(th)
    if n == 0:
        return 1.0
    if 'D' not in th:
        # opponent has never defected: keep cooperating
        return 1.0

    # trailing streaks
    opp_d = 0
    for m in reversed(th):
        if m == 'D':
            opp_d += 1
        else:
            break
    my_d = 0
    for m in reversed(my):
        if m == 'D':
            my_d += 1
        else:
            break
    opp_c = 0
    for m in reversed(th):
        if m == 'C':
            opp_c += 1
        else:
            break

    # was mutual cooperation ever established?
    established = any(a == 'C' and b == 'C' for a, b in zip(my, th))
    # a 'probe' = my C immediately following my own D; failed if opponent answered it with D
    failed_probe = any(
        my[i] == 'C' and my[i - 1] == 'D' and th[i] == 'D' for i in range(1, n)
    )
    # did the opponent ever cooperate in an earlier round while I was defecting?
    prior_opp_c_vs_my_d = any(th[i] == 'C' and my[i] == 'D' for i in range(n - 1))

    last_my = my[-1]
    last_th = th[-1]

    if last_th == 'C':
        if last_my == 'C':
            # mutual cooperation continues
            return 0.98
        if opp_c >= 3:
            # opponent keeps cooperating while I defect -> exploitable, keep defecting
            return 0.0
        if n >= 4 and th[-1] == 'C' and th[-2] == 'D' and th[-3] == 'C' and th[-4] == 'D':
            # strictly alternating (adversarial) pattern -> defect
            return 0.0
        rec = th[-5:]
        rec_rate = rec.count('C') / len(rec)
        tot_rate = th.count('C') / n
        if my_d <= 2 and rec_rate >= 0.7 and tot_rate >= 0.7:
            # short retaliation against a genuinely cooperative opponent: forgive
            return 0.95
        if my_d >= 3 and not prior_opp_c_vs_my_d:
            # first-ever olive branch from a chronic defector: answer it (probabilistically)
            return 0.6
        if my_d >= 3:
            # deep grudge, opponent has offered cooperation before while I defected
            return 0.05
        if failed_probe:
            return 0.05
        # short grudge against a not-very-cooperative opponent: coin flip on reciprocating
        return 0.5
    else:
        if last_my == 'C':
            # opponent just defected on my cooperation: retaliate
            return 0.02
        # mutual defection
        if established and opp_d >= 2:
            if my_d >= 5:
                return 0.01
            if failed_probe:
                return 0.01
            if opp_d == 2:
                # probe to try to reset cooperation, shortly after it broke down
                return 0.5
            if opp_d <= 5:
                return 0.35
            return 0.02
        # never established cooperation, or opponent just defected once: keep defecting
        return 0.0
