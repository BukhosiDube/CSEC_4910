def strategy(my_moves, their_moves):
    """Noisy, self-reinforcing tit-for-tat with a grim-like lock-in.

    - Round 1, and as long as the opponent has never defected: cooperate for sure.
    - Once the opponent has defected at least once, the Player becomes reactive/noisy:
        * if the opponent defected last round, it retaliates (defects with prob ~0.7);
        * if the opponent defected two rounds ago (but not last round), it may still
          be retaliating (cooperates with prob ~0.55);
        * otherwise it cooperates with high probability (~0.98).
    - The Player's own defections are self-reinforcing: each consecutive defection
      in the current run halves the probability of returning to cooperation, so a
      run of defections quickly becomes absorbing (permanent defection), which is
      what produces the long all-D tails against uncooperative opponents.
    """
    if not their_moves:
        return 1.0

    # While the opponent has never defected, the Player cooperates deterministically.
    if 'D' not in their_moves:
        return 1.0

    # Length of the Player's current run of consecutive defections.
    streak = 0
    for m in reversed(my_moves):
        if m == 'D':
            streak += 1
        else:
            break

    # Base probability of cooperating this round (opponent has defected before).
    if their_moves[-1] == 'D':
        base = 0.30          # strong retaliation right after being defected on
    elif len(their_moves) >= 2 and their_moves[-2] == 'D':
        base = 0.55          # lingering retaliation one round later
    else:
        base = 0.98          # opponent cooperated recently: mostly forgive

    # Self-reinforcement: the longer the current defection run, the harder it is
    # to return to cooperation (runs tend to lock in permanently).
    p = base * (0.5 ** streak)

    if p < 0.0:
        p = 0.0
    if p > 1.0:
        p = 1.0
    return p
