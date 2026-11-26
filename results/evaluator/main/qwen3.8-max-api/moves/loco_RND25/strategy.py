import math

def strategy(my_moves, their_moves):
    n = len(their_moves)
    if n == 0:
        return 0.995
    d = their_moves.count('D')
    if d == 0:
        return 0.99

    # ---- Prior probability that the Player has "given up" (permanent defection) ----
    # Each opponent defection carries a hazard of pushing the Player into an
    # absorbing defecting state. The hazard grows with the number of defections
    # so far, with the opponent's defection rate, and with defections arriving
    # close together.
    p_surv = 1.0
    k = 0
    for i in range(n):
        if their_moves[i] == 'D':
            k += 1
            rate_so_far = k / float(i + 1)
            h = 0.05 + 0.06 * k
            if rate_so_far > 0.30:
                h += 0.20
            if 'D' in their_moves[max(0, i - 5):i]:
                h += 0.10
            if h > 0.65:
                h = 0.65
            p_surv *= (1.0 - h)
    if d >= 2:
        p_surv *= 0.995 ** n   # small per-round hazard once opponent has defected twice
    if p_surv < 1e-12:
        p_surv = 1e-12
    prior_grim = 1.0 - p_surv
    log_odds = math.log(prior_grim / p_surv)

    # ---- Likelihood update from the Player's own recent play ----
    # Under tit-for-tat the Player usually repeats the opponent's previous move;
    # under the given-up state it almost always defects. Recent rounds count
    # more (exponential decay). Only rounds after the opponent's first
    # defection are informative, since giving up requires a defection first.
    first_d = their_moves.index('D')
    start = max(0, n - 15, first_d)
    for i in range(start, n):
        age = n - 1 - i
        w = 0.75 ** age
        if i == 0:
            p_c_tft = 0.98
        else:
            p_c_tft = 0.98 if their_moves[i - 1] == 'C' else 0.10
        p_c_grim = 0.05
        if my_moves[i] == 'C':
            lr = p_c_grim / p_c_tft
        else:
            lr = (1.0 - p_c_grim) / (1.0 - p_c_tft)
        if lr > 0:
            log_odds += w * math.log(lr)
    if log_odds > 12:
        log_odds = 12
    if log_odds < -12:
        log_odds = -12
    p_grim = 1.0 / (1.0 + math.exp(-log_odds))

    # ---- Mix the two behavioural modes ----
    p_c_tft = 0.98 if their_moves[-1] == 'C' else 0.10
    return p_grim * 0.05 + (1.0 - p_grim) * p_c_tft
