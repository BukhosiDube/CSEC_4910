def strategy(my_moves, their_moves):
    my, th = my_moves, their_moves
    n = len(th)
    if n == 0:
        return 1.0
    if "D" not in th:
        return 1.0

    def trail(s, ch):
        k = 0
        for c in reversed(s):
            if c == ch:
                k += 1
            else:
                break
        return k

    my_d = trail(my, "D")      # my current defection streak
    opp_c = trail(th, "C")      # opponent's current cooperation streak
    opp_d = trail(th, "D")      # opponent's current defection streak
    drate = th.count("D") / n   # opponent's overall defection rate

    def episodes(s):
        e, prev = 0, "C"
        for c in s:
            if c == "D" and prev == "C":
                e += 1
            prev = c
        return e

    def retaliated(t):
        # opponent defected right after my first defection following a C
        for i in range(2, t):
            if th[i] == "D" and my[i - 1] == "D" and my[i - 2] == "C":
                return True
        return False

    # permanent "defect lock": opponent defected repeatedly (2+ episodes),
    # defects fairly often, and never punished my defections
    locked = False
    for t in range(6, n + 1):
        pref = th[:t]
        d = pref.count("D")
        if episodes(pref) >= 2 and d / t >= 0.15:
            if d / t >= 0.3 or not retaliated(t):
                locked = True
                break

    # reform probes: opponent was a long-run defector but is now showing C
    if my_d >= 15:
        if opp_c >= 1:
            j = n - opp_c - 1
            run = 0
            while j >= 0 and th[j] == "D":
                run += 1
                j -= 1
            if run >= 13:
                return 1.0
        for j in range(max(0, n - 3), n):
            if th[j] == "C":
                k = j - 1
                run = 0
                while k >= 0 and th[k] == "D":
                    run += 1
                    k -= 1
                if run >= 13:
                    return 1.0

    if th[-1] == "D":
        if locked:
            return 0.0
        # one-time cooperation probe after a cooperative phase broke down
        probed = any(my[i] == "C" and my[i - 1] == "D" and th[i] == "D" and th[i - 1] == "D"
                     for i in range(1, n))
        if (not probed) and ("CCCCC" in th) and opp_d >= 2 and my_d >= 1:
            return 1.0
        return 0.0
    else:
        if my[-1] == "C":
            return 1.0
        if locked:
            return 0.0
        # reformed noisy defector showing scattered cooperation
        if (n >= 20 and opp_c == 1 and th[-5:].count("C") >= 2
                and th[-8:].count("C") >= 3 and drate >= 0.5 and my_d >= 2):
            return 1.0
        if n >= 4 and drate >= 0.5:
            return 0.0
        if my_d == 1:
            return 1.0
        if my_d == 2 and opp_c >= 1 and drate < 0.3:
            return 1.0
        if opp_c >= 2 and my_d <= 3:
            return 1.0
        return 0.0
