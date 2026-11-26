def strategy(my_moves, their_moves):
    """Probability that the Player cooperates in the next round.

    The Player keeps a trust level (starts at 1 = full cooperation):
      - opponent's D halves trust (retaliation / loss of trust)
      - mutual C restores trust quickly (+0.3, capped at 1)
      - own D against opponent's C barely repairs trust (+0.05) and then
        multiplies it by 0.4 (defection is self-reinforcing: exploiting a
        cooperator makes further defection likely, which can spiral into
        permanent defection even against a nice opponent)
    A recent opponent defection (within the last 10 rounds) additionally
    reduces the cooperation probability by 5% per recent D.
    """
    if not their_moves:
        return 1.0

    trust = 1.0
    for m, o in zip(my_moves, their_moves):
        if o == 'C':
            if m == 'C':
                # mutual cooperation: trust rebuilds quickly
                if trust < 1.0:
                    trust = min(1.0, trust + 0.3)
            else:
                # I defected while they cooperated: small repair, then
                # strong self-reinforcement of defection
                trust = min(1.0, trust + 0.05) * 0.4
        else:
            # opponent defected: trust is halved
            trust *= 0.5
        if trust < 0.0:
            trust = 0.0

    # recent provocation slightly suppresses cooperation
    recent = their_moves[-10:]
    prov = recent.count('D')
    p = trust * max(0.0, 1.0 - 0.05 * prov)

    if p < 0.0:
        p = 0.0
    if p > 1.0:
        p = 1.0
    return p
