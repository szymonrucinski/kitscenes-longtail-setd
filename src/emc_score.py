"""Local EMC score of one scene: SRAC class matches between a plan and the motion read from video flow."""

KS = (1.4, 1.6, 1.8, 2.0, 2.5, 3.5)
W_SCALE = dict(zip(KS, (0.09, 0.28, 0.28, 0.09, 0.15, 0.11)))

BOARD = {"S1b": 0.4890, "S2d": 0.5055, "cal": 0.4379}

gate = lambda a, b: (min(a, b) + 0.5) / (max(a, b) + 0.5) >= 0.5

def score(cP, cR, fr=(True, True), fr_gate=True, cis=(0, 1, 2, 3)):
    """scenario_score of emc_calibrated.py on precomputed class lists: (score, gate share, steering share, acceleration share)."""
    tot = g = st = ac = 0
    for ci in cis:
        for sj in range(2):
            if not gate(cP[ci][1][sj], cR[ci][1][sj]):
                continue
            g += 1
            a = cP[ci][0][sj][1] == cR[ci][0][sj][1]
            s = (not (fr_gate and not fr[sj])) and cP[ci][0][sj][0] == cR[ci][0][sj][0]
            ac += a; st += s; tot += a + s
    n = len(cis) * 2
    return tot / (n * 2), g / n, st / n, ac / n

