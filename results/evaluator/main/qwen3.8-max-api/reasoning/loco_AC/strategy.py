def strategy(my_moves, their_moves):
    n = len(their_moves)
    if n == 0:
        return 1.0  # always open with cooperation

    coop_rate = their_moves.count('C') / n

    # does the opponent cooperate right after I defected? (unconditional cooperator test)
    after_D_coop = 0
    after_D_defect = 0
    for i in range(1, n):
        if my_moves[i - 1] == 'D':
            if their_moves[i] == 'C':
                after_D_coop += 1
            else:
                after_D_defect += 1

    # current defection streak of opponent
    streak = 0
    for m in reversed(their_moves):
        if m == 'D':
            streak += 1
        else:
            break

    unconditional_cooperator = after_D_coop >= 2 and after_D_coop > after_D_defect

    if their_moves[-1] == 'C':
        # opponent cooperated last round
        if unconditional_cooperator:
            # they keep cooperating regardless of my defections -> exploit them
            return 0.0
        # otherwise reciprocate cooperation
        return 1.0

    # opponent defected last round
    # chronic defector: give up on cooperation entirely
    if coop_rate < 0.35:
        return 0.0
    if streak >= 5:
        # long defection streak from a generally mixed opponent: nearly always defect
        return 0.05
    if coop_rate >= 0.6:
        # generally cooperative opponent who just defected:
        # mostly punish, occasionally forgive to try to restore cooperation
        return 0.1
    return 0.0
