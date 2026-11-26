def strategy(my_moves, their_moves):
    my, th = my_moves, their_moves
    n = len(my)
    if n == 0:
        return 1.0

    def frac(lst):
        if not lst:
            return None
        return sum(1 for c in lst if c == "C") / len(lst)

    def trailing_run(seq, ch):
        r = 0
        for c in reversed(seq):
            if c == ch:
                r += 1
            else:
                break
        return r

    def probe_failed():
        # a cooperative probe (my C right after my own D) that was met with a D
        for i in range(1, n - 1):
            if my[i] == "C" and my[i - 1] == "D" and th[i + 1] == "D":
                return True
        return False

    opp_rate = sum(1 for c in th if c == "C") / n

    # Opponent defected on round one: grudge -> defect, with rare probes
    if th[0] == "D":
        if not probe_failed():
            if th[-1] == "C" and trailing_run(th[:-1], "D") >= 3 and n >= 8:
                return 0.45  # reciprocate an olive branch once
            if n >= 25 and all(m == "D" for m in my[1:]):
                return 0.06  # rare spontaneous probe in a long feud
        return 0.0

    # Opponent has never defected: keep cooperating
    if "D" not in th:
        return 1.0

    # conditional response statistics
    afterC = [th[i] for i in range(1, n) if my[i - 1] == "C"]
    afterD = [th[i] for i in range(1, n) if my[i - 1] == "D"]
    fC = frac(afterC)
    fD = frac(afterD)
    if fC is None:
        fC = opp_rate
    if fD is None:
        fD = opp_rate

    # opponent keeps cooperating despite my defections -> exploit it
    if len(afterD) >= 4 and fD >= fC - 0.05:
        return 0.0

    # erratic, low-cooperation opponent -> give up on cooperation
    if fC - fD > 0.3 and opp_rate < 0.6:
        return 0.0
    if opp_rate < 0.45:
        return 0.0

    # otherwise tit-for-tat
    if th[-1] == "C":
        return 1.0

    # opponent in a defection streak: defect, but occasionally probe
    streak = trailing_run(th, "D")
    mutual = sum(1 for a, b in zip(my, th) if a == "C" and b == "C")
    if mutual >= 8 and 2 <= streak <= 20:
        if not probe_failed():
            return 0.12
        if streak >= 8:
            return 0.05
    return 0.0
