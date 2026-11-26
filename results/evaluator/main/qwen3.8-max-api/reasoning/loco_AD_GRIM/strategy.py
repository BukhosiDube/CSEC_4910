def strategy(my_moves, their_moves):
    n = len(their_moves)
    if n == 0:
        return 1.0
    mine, their = my_moves, their_moves

    # Opponent has never defected: keep cooperating.
    if 'D' not in their:
        return 1.0

    coop_rate = their.count('C') / n

    dstreak = 0
    for c in reversed(their):
        if c == 'D':
            dstreak += 1
        else:
            break
    cstreak = 0
    for c in reversed(their):
        if c == 'C':
            cstreak += 1
        else:
            break
    my_dstreak = 0
    for c in reversed(mine):
        if c == 'D':
            my_dstreak += 1
        else:
            break

    # length of opponent's D-run immediately preceding the current C-streak
    run_before_c = 0
    if cstreak > 0:
        i = n - cstreak - 1
        while i >= 0 and their[i] == 'D':
            run_before_c += 1
            i -= 1

    betrayals = sum(1 for a, b in zip(mine, their) if a == 'C' and b == 'D')
    exploited = sum(1 for a, b in zip(mine, their) if a == 'D' and b == 'C')

    # rounds since one of my cooperation attempts was met with defection
    r_since_fail = None
    for i in range(n - 1, -1, -1):
        if mine[i] == 'C' and their[i] == 'D':
            r_since_fail = n - 1 - i
            break

    defector_type = coop_rate < 0.4 or (their[0] == 'D' and coop_rate < 0.6)

    if their[-1] == 'D':
        # Fresh betrayal: punish immediately.
        if mine[-1] == 'C':
            return 0.0
        # Short mutual-defection spiral with a basically cooperative opponent:
        # occasionally try to restart cooperation.
        if dstreak >= 2 and my_dstreak >= 2 and dstreak <= 3 and not defector_type:
            return 0.4
        # Opponent looks like it is retaliating against my defection: probe peace.
        if (dstreak == 1 and 1 <= my_dstreak <= 2 and n >= 2
                and their[-2] == 'C' and mine[-2] == 'D' and not defector_type):
            return 0.5
        # Tit-for-tat region with possible forgiveness test after a long prior
        # cooperative relationship was broken.
        if 2 <= dstreak <= 4 and not defector_type:
            if r_since_fail is None:
                return 0.5
            if dstreak == 2:
                return 0.45
            return 0.2
        if dstreak >= 6 and not defector_type:
            if r_since_fail is None or r_since_fail >= 8:
                return 0.2
        return 0.0

    # Opponent cooperated last round.
    if defector_type:
        # A lone C after a very long defection run: consider testing cooperation.
        if run_before_c >= 8 and (r_since_fail is None or r_since_fail >= 8):
            return 0.5
        if run_before_c >= 3 and n < 10:
            return 0.4
        return 0.0  # otherwise exploit the defector's occasional cooperations

    # Cooperative-type opponent currently cooperating.
    if my_dstreak == 0:
        return 1.0
    if my_dstreak == 1:
        # Single punishment round: usually restore cooperation.
        return 0.7 if betrayals <= 1 else 0.5
    # I have been defecting for several rounds.
    if exploited >= 5 and their[-6:].count('D') <= 1:
        return 0.0  # opponent tolerates my defection: exploit permanently
    if cstreak >= 4 and their[-6:].count('D') == 0:
        return 0.0
    if cstreak >= 2 and run_before_c >= 2:
        return 0.5  # cooperation seems to be recovering
    return 0.2
