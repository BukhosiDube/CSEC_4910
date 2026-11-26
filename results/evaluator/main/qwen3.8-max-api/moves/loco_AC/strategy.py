def strategy(my_moves, their_moves):
    my = list(my_moves)
    their = list(their_moves)
    if not their:
        return 1.0
    n = len(their)
    d = their.count("D")
    if d == 0:
        # opponent has never defected: keep cooperating (essentially deterministic)
        return 1.0
    c_total = n - d
    c_rate = c_total / n

    # length of my current run of defections
    streak = 0
    for m in reversed(my):
        if m == "D":
            streak += 1
        else:
            break

    # probability of an occasional cooperative "test" while in defection mode
    if c_total == 0:
        p_test = 0.002      # opponent only ever defected: almost never test
    elif c_total < 5:
        p_test = 0.006
    else:
        p_test = 0.02       # opponent has shown cooperation: occasional probe

    if their[-1] == "D":
        # retaliate almost surely after an opponent defection
        return p_test

    # opponent's last move was C: how many defections did that C end?
    gap = 0
    for m in reversed(their[:-1]):
        if m == "D":
            gap += 1
        else:
            break

    # a rare C from a heavily defecting opponent looks like a regime change:
    # reciprocate once as a test
    if gap >= 3 and c_rate <= 0.3:
        return 0.6

    if c_rate < 0.25:
        # opponent defects heavily: stay in defection mode
        return max(p_test, 0.06)

    if their[0] == "D":
        # betrayed in round 1: much less forgiving afterwards
        if streak == 0:
            return 0.9
        if streak == 1:
            return 0.25
        if streak == 2:
            return 0.15
        return p_test

    # reasonably cooperative opponent: tit-for-tat with stochastic grudges
    if streak == 0:
        return 0.98
    if streak == 1:
        return 0.8
    if streak == 2:
        return 0.5
    return p_test
