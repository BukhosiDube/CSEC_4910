def strategy(my_moves, their_moves):
    n = len(my_moves)
    if n == 0:
        return 1.0
    # Opponent never defected: keep cooperating (opening/cooperative phase)
    if "D" not in their_moves:
        return 1.0
    # Opponent never cooperated: defect forever
    if "C" not in their_moves:
        return 0.0

    oppC = their_moves.count("C")
    coop_rate = oppC / n

    # times opponent cooperated while I defected (pushover evidence)
    dc_count = sum(1 for a, b in zip(my_moves, their_moves) if a == "D" and b == "C")

    # has opponent ever punished one of my unprovoked defections?
    retaliation = False
    for t in range(1, n - 1):
        if my_moves[t] == "D" and their_moves[t - 1] == "C" and their_moves[t + 1] == "D":
            retaliation = True
            break

    # did a peace offer (my C after my own D) already get exploited?
    failed_attempt = any(
        t >= 1 and my_moves[t] == "C" and their_moves[t] == "D" and my_moves[t - 1] == "D"
        for t in range(n)
    )

    if their_moves[-1] == "D":
        # opponent looks like tit-for-tat (mirrors my previous move) -> cooperate
        if (n >= 3 and their_moves[-1] == my_moves[-2]
                and their_moves[-2] == my_moves[-3]
                and "C" in their_moves[-3:]):
            return 1.0
        # I defected unprovoked last round and opponent (mostly nice) punished: apologize
        if n >= 2 and my_moves[-1] == "D" and their_moves[-2] == "C" and coop_rate >= 0.5:
            return 1.0
        # mutual-defection streak against an opponent who has shown some cooperation:
        # occasionally try to restore cooperation (once)
        streak = 0
        for a, b in zip(reversed(my_moves), reversed(their_moves)):
            if a == "D" and b == "D":
                streak += 1
            else:
                break
        if (streak >= 1 and not failed_attempt and coop_rate >= 0.2 and oppC >= 2):
            return 0.4
        return 0.0
    else:
        # opponent cooperated last round
        # exploit pushovers: they keep cooperating after my defections, never punish,
        # and defect often enough not to be a genuine reciprocator
        if dc_count >= 3 and (n - oppC) / n >= 0.15 and not retaliation:
            return 0.0
        return 1.0
