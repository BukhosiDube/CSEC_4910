import math

def strategy(my_moves, their_moves):
    n = len(their_moves)
    if n == 0:
        return 0.99
    # Opponent has never defected: keep cooperating (tiny noise)
    if "D" not in their_moves:
        return 0.99
    # Opponent defected last round: retaliate almost surely (tit-for-tat)
    if their_moves[-1] == "D":
        return 0.06
    # Opponent cooperated last round but has defected before
    # Length of the Player's current run of D's
    run = 0
    for m in reversed(my_moves):
        if m == "D":
            run += 1
        else:
            break
    if my_moves[-1] == "C":
        # Both cooperated last round: cooperate with probability falling
        # in the opponent's overall defection rate
        rate = their_moves.count("D") / float(n)
        return max(0.07, 1.0 - 1.3 * rate)
    # Player defected last round, opponent cooperated: possible forgiveness.
    # Willingness to return to C decays with how long the Player's own
    # D-run has lasted (this produces the observed permanent "give-up" games).
    p = 0.8 * math.exp(-0.8 * (run - 1))
    # Opponent's current run of C, and the run of D immediately before it
    i = n - 1
    while i >= 0 and their_moves[i] == "C":
        i -= 1
    cstreak = n - 1 - i
    j = i
    while j >= 0 and their_moves[j] == "D":
        j -= 1
    drun = i - j
    # A C following a long opponent D-run earns a fresh look (second chance)
    if drun >= 3:
        p = max(p, 0.3)
    return min(p, 0.85)
