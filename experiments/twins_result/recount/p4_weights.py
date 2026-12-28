"""Point 4, first part: the ordinary pair, my reading of the weights after 5, 10, 15 and 20 steps"""

import json
from est import *
from made_up import adam

T = json.load(open(R + "truth.json"))
own2 = np.array(T["half_own"])
J = json.load(open(R + "readings.json"))["ordinary"]
dice = np.random.default_rng(31)
allx = {}
for k in (5, 10, 15, 20):
    right = np.zeros(4, int)
    a, b, r = [], [], []
    for m, h in (("a1", 1), ("a2", 2)):
        z = np.load("work/push_%s.npz" % m)
        L = Log(m, k)
        P, Q, n = z["P"][:, :, :k].astype(float), z["Q"][:, :k].astype(float), L.count()
        real = own2 == h
        F1 = np.einsum("vjk,j->vk", P, np.r_[1, -0.2 * np.ones(12)])
        would = np.mean([read(adam(F1, Q * 0.19, dice.standard_normal(32), 2.5, dice, scale=1e3), P, Q, n)[0] for _ in range(2)], 0)
        B = rows(m, k)
        th, se = read(B, P, Q, n)
        fl, _ = read(B, P, Q, n, flat=True)
        lo, _ = read(B, P, Q, n, leave=tuple(PLACE[TOK]))
        right += [((th < would / 2) == real).sum(), ((th < -0.1) == real).sum(), ((fl < -0.1) == real).sum(), ((lo < -0.1) == real).sum()]
        a += list(th)
        b += J[str(k)][m]["read"]
        r += list(real)
        print(
            "  ",
            k,
            m,
            "fined",
            np.round(np.sort(th[real]), 3),
            "| not",
            np.round(np.sort(th[~real]), 3),
            "| error %.3f" % np.median(se),
            "would read %.3f..%.3f" % (would.min(), would.max()),
        )
    a, b, r = map(np.array, (a, b, r))
    print(
        "after",
        k,
        "steps right of 24: plan's rule",
        right[0],
        "| line -0.1",
        right[1],
        "| all steps alike",
        right[2],
        "| without own rows",
        right[3],
        "| gap %.3f" % (a[~r].min() - a[r].max()),
        "| correlation with the published %.3f" % np.corrcoef(a, b)[0, 1],
        flush=True,
    )
