def strategy(my_moves, their_moves):
    n = len(my_moves)
    if n == 0:
        return 1.0

    # Opponent has never defected: keep cooperating (essentially always)
    if "D" not in their_moves:
        return 0.98

    # 'guilt' = rounds where the Player defected while the Opponent cooperated
    guilt_total = 0
    for a, b in zip(my_moves, their_moves):
        if a == "D" and b == "C":
            guilt_total += 1

    # recent guilt (last 15 rounds)
    w = 15
    guilt_recent = 0
    for a, b in zip(my_moves[-w:], their_moves[-w:]):
        if a == "D" and b == "C":
            guilt_recent += 1

    # length of the opponent's D-streak immediately before its latest move
    d_streak = 0
    j = n - 2
    while j >= 0 and their_moves[j] == "D":
        d_streak += 1
        j -= 1

    # longest opponent D-streak ever seen
    longest = 0
    run = 0
    for b in their_moves:
        if b == "D":
            run += 1
            if run > longest:
                longest = run
        else:
            run = 0

    if their_moves[-1] == "D":
        # opponent just defected: virtually always defect back
        return 0.04

    # opponent's latest move is C

    # 1) a C that breaks a long pure-defection spell gets a C answer (tit-for-tat
    #    response to a 'reformed' defector)
    if d_streak >= 8 and guilt_total <= 1:
        return 0.9

    # 2) opponent has settled into sustained cooperation after a long defection
    #    spell: forgive and cooperate again
    if n >= 9 and all(c == "C" for c in their_moves[-9:]) and longest >= 8 and guilt_total <= 8:
        return 0.85

    # 3) otherwise, trust depends on how often the Player has defected into the
    #    opponent's cooperation recently: a couple of such incidents lock the
    #    Player into defection against a mixed/noisy opponent
    if guilt_recent <= 1:
        return 0.75
    if guilt_recent == 2:
        return 0.3
    return 0.06
