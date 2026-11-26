def strategy(my_moves, their_moves):
    my = my_moves
    th = their_moves
    n = len(th)
    if n == 0:
        return 1.0
    if 'D' not in th:
        return 0.98
    EPS = 0.04    # execution noise
    GAMMA = 0.25  # chance of permanently giving up per exploitation
    DEAD_C = 0.02  # chance of playing C once in the permanent-defect state
    if th[0] == 'D':
        if 'C' not in th:
            return 0.02
        first_c = th.index('C')
        if first_c == n - 1:
            # decision point: forgive the opponent's opening defection?
            feud = first_c
            return min(0.95, 0.6 + 0.02 * feud)
        # was the grudge forgiven? (player played C shortly after opp's first C)
        window = range(first_c + 1, min(n, first_c + 4))
        forgave = any(my[j] == 'C' for j in window)
        if not forgave:
            return 0.02
        return _tft_mode(my, th, first_c + 1, EPS, GAMMA, DEAD_C)
    return _tft_mode(my, th, 0, EPS, GAMMA, DEAD_C)


def _tft_mode(my, th, start, EPS, GAMMA, DEAD_C):
    # Bayesian filter over whether the Player is still in tit-for-tat mode
    # or has permanently given up (always D).
    p = 1.0  # probability still in TFT mode
    for i in range(start, len(th)):
        # prediction: an exploitation (my C, their D) may trigger permanent defection
        if my[i] == 'C' and th[i] == 'D':
            p *= (1.0 - GAMMA)
        # update: compare actual move with what TFT would have played
        intended = 'C' if i == start else th[i - 1]
        if my[i] == intended:
            if intended == 'C':
                p = p * (1 - EPS) / (p * (1 - EPS) + (1 - p) * EPS)
            # matching a D intention is uninformative (both states play D)
        else:
            if intended == 'C':
                p = p * EPS / (p * EPS + (1 - p) * 0.98)
            else:
                p = p * EPS / (p * EPS + (1 - p) * DEAD_C)
    intended_next = 'C' if th[-1] == 'C' else 'D'
    if intended_next == 'C':
        return p * (1 - EPS) + (1 - p) * DEAD_C
    else:
        return p * EPS + (1 - p) * DEAD_C
