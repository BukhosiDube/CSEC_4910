def strategy(my_moves, their_moves):
    if not their_moves:
        return 1.0

    n = len(their_moves)

    # If opponent has never cooperated, always defect
    if all(m == 'D' for m in their_moves):
        return 0.0

    # Count how opponent responds to my defections
    forgives = 0
    retaliations = 0
    for i in range(n - 1):
        if my_moves[i] == 'D':
            if their_moves[i + 1] == 'C':
                forgives += 1
            else:
                retaliations += 1

    # Count my consecutive defections
    my_d_streak = 0
    for m in reversed(my_moves):
        if m == 'D':
            my_d_streak += 1
        else:
            break

    # Count opponent's consecutive D's before the last round
    opp_d_before = 0
    if n >= 2:
        for m in reversed(their_moves[:-1]):
            if m == 'D':
                opp_d_before += 1
            else:
                break

    # If opponent cooperated last round
    if their_moves[-1] == 'C':
        # Check for exploitation mode
        if forgives >= 3 and retaliations == 0:
            if my_d_streak > 0:
                return 0.05
            return 0.3

        if my_moves[-1] == 'C':
            return 0.95

        # I defected, opponent cooperated
        # Restore after long mutual defection
        if my_d_streak >= 5 and opp_d_before >= 5:
            return 0.9

        # Return to cooperation after brief retaliation
        if retaliations > 0:
            return 0.9
        if forgives >= 2:
            return 0.1
        return 0.8

    # Opponent defected last round

    # Tit-for-tat recognition: opponent mirrors my previous move
    if n >= 4 and my_moves[-1] == 'C' and my_moves[-2] == 'D':
        matches = 0
        for i in range(2, min(n, 5)):
            if their_moves[n - i] == my_moves[n - i - 1]:
                matches += 1
        if matches >= 2:
            return 0.8

    # Restore attempt after mutual D in previously cooperative game
    mutual_d = 0
    for i in range(n - 1, -1, -1):
        if my_moves[i] == 'D' and their_moves[i] == 'D':
            mutual_d += 1
        else:
            break

    if 2 <= mutual_d <= 4 and n - mutual_d >= 5:
        pre_coop = sum(1 for i in range(n - mutual_d)
                       if my_moves[i] == 'C' and their_moves[i] == 'C')
        if pre_coop >= (n - mutual_d) * 0.5:
            return 0.4

    return 0.05
