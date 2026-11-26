def strategy(my_moves, their_moves):
    n = len(their_moves)
    if n == 0:
        return 1.0

    th = their_moves
    d_total = th.count("D")

    # Opponent has never defected: keep cooperating (assume possible tit-for-tat).
    if d_total == 0:
        return 1.0

    # Distrust flag: opponent defected right at the start (rounds 1-2) and
    # accumulated at least 2 defections within the first 9 rounds. Such an
    # opponent is treated as untrustworthy/exploitable: the Player defects
    # from then on whenever it would otherwise cooperate.
    flag = False
    if n >= 2 and (th[0] == "D" or th[1] == "D"):
        if th[:9].count("D") >= 2:
            flag = True

    # Reconciliation: at some point the opponent broke a very long (>=20)
    # defection run with a cooperative move. The Player then reciprocates
    # cooperation for the rest of the game.
    recon = False
    run = 0
    for m in th:
        if m == "D":
            run += 1
        else:
            if run >= 20:
                recon = True
            run = 0

    if th[-1] == "D":
        # Opponent defected last round: default to retaliation/defection.
        streak = 0
        for m in reversed(th):
            if m == "D":
                streak += 1
            else:
                break
        # Length of the cooperation run immediately before this defection streak.
        prior = 0
        for m in reversed(th[:n - streak]):
            if m == "C":
                prior += 1
            else:
                break
        # One forgiveness attempt: if cooperation had been established (>=5
        # consecutive opponent C's before the breakdown) and the opponent is
        # on its 2nd or 3rd consecutive defection, try cooperating once.
        if (not flag) and prior >= 5 and streak in (2, 3):
            # Only if the Player has not already tried cooperating during this
            # particular defection streak (responses to the streak's D's are
            # the Player's moves from index n-streak+1 onward).
            if "C" not in my_moves[n - streak + 1:]:
                return 1.0
        return 0.0
    else:
        # Opponent cooperated last round.
        if recon:
            return 1.0
        crate = (n - d_total) / n
        # Against noisy/unreliable opponents (low cooperation rate) the Player
        # gives up and defects for the rest of the game.
        if crate < 0.75:
            return 0.0
        # Early-betrayal opponents who keep cooperating get exploited.
        if flag:
            return 0.0
        return 1.0
