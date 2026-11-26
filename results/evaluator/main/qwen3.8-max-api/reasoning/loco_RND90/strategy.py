def strategy(my_moves, their_moves):
    n = len(their_moves)
    if n == 0:
        return 1.0
    if 'D' not in their_moves:
        # opponent has been perfectly cooperative: keep cooperating
        return 1.0

    rate = their_moves.count('C') / n
    last = their_moves[-1]

    # detect a "pushover": opponent keeps cooperating after my defections
    d_idx = [i for i in range(n) if my_moves[i] == 'D']
    after_d = None
    if len(d_idx) >= 6:
        after_d = sum(1 for i in d_idx if their_moves[i] == 'C') / len(d_idx)

    if rate >= 0.55:
        # opponent is basically cooperative
        if after_d is not None and after_d >= 0.75 and len(d_idx) >= 8:
            # forgiving opponent that tolerates my defections: exploit it
            return 0.05
        if last == 'C':
            return 0.9
        if my_moves and my_moves[-1] == 'D':
            # mutual defection last round: try to break the spiral
            return 0.4
        # punish a defection
        return 0.1
    else:
        # opponent is basically a defector: defect, one reconciliation probe
        probed = any(m == 'C' for m in my_moves[1:])
        if last == 'C' and not probed:
            # length of the opponent's defection streak just ended
            streak = 0
            for c in reversed(their_moves[:-1]):
                if c == 'D':
                    streak += 1
                else:
                    break
            if streak >= 5:
                return 0.5   # genuine attempt to restore cooperation
            return 0.15
        return 0.0
