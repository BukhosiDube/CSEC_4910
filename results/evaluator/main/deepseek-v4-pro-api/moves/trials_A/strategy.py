def strategy(my_moves, their_moves):
    """Decision rule inferred for the Player.

    - Round 1: cooperate.
    - If the opponent has never defected: keep cooperating (essentially surely).
    - Once the opponent has defected: retaliate with D (cooperate only with tiny
      probability ~0.02) whenever the opponent's last move was D.
    - If the opponent's last move was C and the Player's last move was C:
      cooperate with high probability (~0.95) - cooperation is stable but slightly
      noisy once the opponent has shown willingness to defect.
    - If the Player is in a defection streak and the opponent just played C:
      * if that C is the FIRST round after an opponent defection streak ended
        (a "fresh" offer of cooperation), the Player forgives and returns to C
        with a probability that decays with the number of defection episodes the
        opponent has produced (about 0.75 for the first episode, roughly halving
        each additional episode, floor 0.05);
      * if the opponent has already been cooperating for more than one round,
      the Player stays locked in defection (forgiveness probability ~0.02).
    """
    their = their_moves
    mine = my_moves

    if not their:
        return 1.0  # always open with C

    # Opponent has a spotless record: pure cooperation.
    if 'D' not in their:
        return 0.995

    # Opponent defected last round: punish (tiny chance of a slip toward C).
    if their[-1] == 'D':
        return 0.02

    # Opponent cooperated last round.
    if mine and mine[-1] == 'C':
        # Mutual cooperation (post-defection): stable but slightly noisy.
        return 0.95

    # Player defected last round, opponent just cooperated.
    # Is this the first C right after an opponent D-run (a fresh offer)?
    fresh = (len(their) >= 2 and their[-2] == 'D')
    if fresh:
        # Count opponent defection episodes (maximal runs of D).
        episodes = 0
        prev = 'C'
        for m in their:
            if m == 'D' and prev != 'D':
                episodes += 1
            prev = m
        p = 0.75 * (0.55 ** (episodes - 1)) if episodes >= 1 else 0.75
        return max(p, 0.05)

    # Opponent has been cooperating for a while; the Player missed its chance
    # to forgive and stays locked in defection.
    return 0.02
