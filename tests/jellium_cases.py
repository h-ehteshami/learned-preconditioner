"""Cells shared by the GPAW reference runs and the tests."""

LXY, RS, DZ, Z, SIG, V0 = 5.0, 3.0, 4.0, 2.0, 1.0, 2.0


def _ions(zs):
    return [((LXY / 2, LXY / 2, z), Z, SIG, V0) for z in zs]


CASES = {
    "M":     dict(L=(LXY, LXY, 20.0), jellium=[(0.0, 20.0, RS)], ions=[]),
    "I":     dict(L=(LXY, LXY, 20.0), jellium=[], ions=_ions([2.0, 6.0, 10.0, 14.0, 18.0])),
    "V":     dict(L=(LXY, LXY, 20.0), jellium=[], ions=[]),
    "M+I":   dict(L=(LXY, LXY, 33.0), jellium=[(1.5, 17.5, RS)], ions=_ions([20.0, 24.0, 28.0, 32.0])),
    "M+V":   dict(L=(LXY, LXY, 40.0), jellium=[(12.0, 28.0, RS)], ions=[]),
    "I+V":   dict(L=(LXY, LXY, 40.0), jellium=[], ions=_ions([14.0, 18.0, 22.0, 26.0])),
    "M+I+V": dict(L=(LXY, LXY, 46.0), jellium=[(2.0, 16.0, RS)], ions=_ions([18.5, 22.5, 26.5, 30.5])),
}

SYMMETRIC = {"M+V": 20.0, "I+V": 20.0}
