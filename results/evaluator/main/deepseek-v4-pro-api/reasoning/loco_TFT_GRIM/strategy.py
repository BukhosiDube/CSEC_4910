def strategy(my_moves, their_moves):
    my = my_moves
    th = their_moves
    n = len(th)
    if n == 0:
        return 1.0

    c = th.count('C')
    rate = c / n

    # Flag: a previous attempt to restore cooperation (my C right after my own D)
    # was met with defection while the opponent had been mostly cooperative.
    failed = False
    for i in range(1, n):
        if my[i] == 'C' and th[i] == 'D' and my[i - 1] == 'D':
            if th[:i + 1].count('C') / (i + 1) >= 0.5:
                failed = True
                break

    # Opponent's trailing D-streak
    os_ = 0
    for i in range(n - 1, -1, -1):
        if th[i] == 'D':
            os_ += 1
        else:
            break

    # Evidence about whether opponent keeps cooperating after my defections
    nD = 0
    cd = 0
    for i in range(n - 1):
        if my[i] == 'D':
            nD += 1
            if th[i + 1] == 'C':
                cd += 1

    recent = th[-5:].count('C') / min(5, n)

    # Trailing mutual-defection streak
    s = 0
    for i in range(n - 1, -1, -1):
        if my[i] == 'D' and th[i] == 'D':
            s += 1
        else:
            break

    if th[-1] == 'D':
        # Tit-for-tat detection: opponent recently offered a big cooperative break
        # (first C after a long all-D stretch), I reciprocated it, and they defected
        # once since -- try cooperation again.
        if not failed and s <= 2 and os_ <= 2 and 0 <= n - 1 - os_ < n:
            j = n - 1 - os_
            if th[j] == 'C':
                st = 0
                for k in range(j - 1, -1, -1):
                    if th[k] == 'D':
                        st += 1
                    else:
                        break
                if st >= 10 and my[j] == 'C':
                    return 1.0
        # Restoration attempt after a betrayal of a long cooperative relationship:
        # after 2-4 rounds of mutual defection, try one cooperative overture.
        if not failed and s in (2, 3, 4) and rate >= 0.5:
            start = n - os_
            pre = th[max(0, start - 10):start]
            if len(pre) >= 3 and pre.count('C') / len(pre) >= 0.9:
                return 1.0
        return 0.0

    # Opponent cooperated last round.
    # Exploit pushovers: they keep cooperating even after my defections.
    if nD >= 3 and cd >= 0.6 * nD and recent >= 0.5:
        return 0.0
    # D-streak immediately before this C
    ps = 0
    for i in range(n - 2, -1, -1):
        if th[i] == 'D':
            ps += 1
        else:
            break
    # Reciprocate a first cooperation after a very long all-D stretch.
    if ps >= 10 and c <= 2:
        return 1.0
    # Reciprocate a cooperative overture after a moderate D-streak.
    if ps >= 3 and rate >= 0.45:
        return 1.0
    # Against a mostly-defecting opponent, keep defecting.
    if nD >= 5 and rate < 0.45:
        return 0.0
    # Stable cooperation.
    if recent >= 0.7 and rate >= 0.5:
        return 1.0
    return 0.0
