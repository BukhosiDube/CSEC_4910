def strategy(my_moves, their_moves):
    # Win-Stay, Lose-Shift (Pavlov).
    # Round 1: cooperate.
    # Afterwards: repeat the previous move if the previous round's moves
    # "matched" (both C -> payoff 3, or both D -> payoff 1 means "lose",
    # so shift... see below), otherwise switch.
    # Concretely the observed rule is: play C iff last round's two moves
    # were equal (CC or DD), play D iff they differed (CD or DC).
    # This is exactly WSLS with payoffs CC=3, DC=5 (win -> stay),
    # CD=0, DD=1 (lose -> shift), and it reproduces:
    #   - all-C opponent -> always C
    #   - all-D opponent -> strict alternation C,D,C,D,...
    #   - noisy opponents -> move-by-move best-response dynamics
    # A tiny error probability accounts for rare observed deviations
    # (e.g. the single defection after 25 mutual cooperations in Game 5).
    eps = 0.01  # small tremble probability
    if not my_moves:
        return 1.0 - eps
    matched = (my_moves[-1] == their_moves[-1])
    p = 1.0 if matched else 0.0
    return eps + (1.0 - 2.0 * eps) * p
