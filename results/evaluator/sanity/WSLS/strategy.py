def strategy(my_moves, their_moves):
    # Pavlov (Win-Stay, Lose-Shift), starting with C.
    # A round is a "win" (payoff 3 or 5) exactly when the opponent played C;
    # it is a "loss" (payoff 0 or 1) when the opponent played D.
    # After a win the Player repeats their own previous move; after a loss
    # they switch it. This is equivalent to: play C next iff both players
    # made the SAME move in the last round.
    # A tiny probability of error is included because a small number of
    # observed rounds deviate from the deterministic rule.
    if not my_moves:
        return 0.99  # cooperate on the first round
    same = (my_moves[-1] == their_moves[-1])
    return 0.99 if same else 0.01
