def strategy(my_moves, their_moves):
    n = len(their_moves)
    if n == 0:
        return 1.0
    if 'D' not in their_moves:
        return 0.99
    # length of the Player's current run of consecutive D's
    streak = 0
    for m in reversed(my_moves):
        if m == 'D':
            streak += 1
        else:
            break
    # opponent's lifetime cooperation rate
    crate = their_moves.count('C') / float(n)
    # probe probability once the Player has "locked in" to defection:
    # larger if the opponent has historically been cooperative
    base_locked = 0.03 + 0.05 * crate
    last = their_moves[-1]
    if last == 'D':
        if streak == 0:
            # tit-for-tat punishment of a fresh defection
            return 0.05
        return 0.8 * base_locked
    else:
        if streak == 0:
            # healthy cooperation, tiny noise
            return 0.98
        if streak == 1:
            # one punishment round: likely forgive if opponent went back to C
            return 0.7
        if streak == 2:
            return 0.3
        # locked in to D, occasional probe back toward cooperation
        return base_locked
