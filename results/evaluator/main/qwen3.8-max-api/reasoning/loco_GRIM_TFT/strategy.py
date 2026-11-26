def strategy(my_moves, their_moves):
    n = len(their_moves)
    if n == 0:
        return 1.0  # always open with cooperation

    # Opponent has never defected: keep cooperating.
    if "D" not in their_moves:
        return 1.0

    # Count times my cooperation was answered with defection
    # (the very first round's sucker payoff does not count toward the grudge).
    exploits = 0
    for i in range(1, n):
        if my_moves[i] == "C" and their_moves[i] == "D":
            exploits += 1

    # Permanent grudge after being burned twice.
    if exploits >= 2:
        return 0.0

    # Have I already made a conciliation attempt
    # (a C played right after a round of mutual defection)?
    attempted = False
    for i in range(1, n):
        if (my_moves[i] == "C" and their_moves[i] == "D"
                and my_moves[i-1] == "D" and their_moves[i-1] == "D"):
            attempted = True

    if their_moves[-1] == "C":
        # Opponent cooperated last round.
        # Distrust a lone C that just broke a long defection streak.
        streak = 0
        j = n - 2
        while j >= 0 and their_moves[j] == "D":
            streak += 1
            j -= 1
        if streak >= 5:
            return 0.0
        # Otherwise forgive and return to cooperation (tit-for-tat).
        return 1.0
    else:
        # Opponent defected last round: punish with D...
        k = 0
        j = n - 1
        while j >= 0 and my_moves[j] == "D" and their_moves[j] == "D":
            k += 1
            j -= 1
        # ...but try one conciliation attempt after a stretch of mutual
        # defection, provided the opponent has shown willingness to cooperate
        # and no attempt has been made yet.
        if not attempted and k >= 2 and their_moves.count("C") >= 2:
            return 1.0
        return 0.0
