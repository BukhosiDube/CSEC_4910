def strategy(my_moves, their_moves):
    my = list(my_moves)
    their = list(their_moves)
    if not their:
        return 1.0
    n = len(their)
    c = their.count("C")
    last = their[-1]
    ov = c / n

    # length of my current run of defections (retaliation / grudge indicator)
    s = 0
    for m in reversed(my):
        if m == "D":
            s += 1
        else:
            break

    # number of separate defection runs in opponent's history (erraticism)
    runs = 0
    prev = "C"
    for t in their:
        if t == "D" and prev == "C":
            runs += 1
        prev = t

    if last == "C":
        if c == n:
            # opponent has always cooperated: player cooperates for sure
            return 1.0
        if s >= 2 and runs <= 1:
            # long defection stand-off broken by a 'clean' opponent (one long
            # D-run now ending in C): player accepts the reformation
            return 0.9
        if s >= 2 and runs == 2 and n >= 2 and their[-2] == "C":
            base = 0.55
        elif s == 0:
            base = 0.9
        elif s == 1:
            base = 0.75
        elif s == 2:
            base = 0.45
        else:
            base = 0.12
        if runs >= 3:
            factor = 0.3 + 0.7 * ov   # erratic opponent: trust erodes
        else:
            factor = 0.7 + 0.3 * ov   # fairly clean opponent
        return base * factor
    else:
        # opponent defected last round
        if s >= 3:
            return 0.02              # entrenched grudge
        if ov <= 0.5:
            return 0.02              # opponent mostly a defector
        # mostly-cooperative opponent: an isolated D is often forgiven
        return min(0.7, (ov - 0.5) * 1.5)
