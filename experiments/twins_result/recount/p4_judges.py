"""Point 4, second part: the three judges of the log, recounted: how did each word fare from the first step to the last, in standard errors; the six lowest are called fined"""

import json
from est import *

T = json.load(open(R + "truth.json"))
own2 = np.array(T["half_own"])
J = json.load(open(R + "readings.json"))["ordinary"]


def six(x, real):
    f = np.zeros(12, bool)
    f[np.argsort(x, kind="stable")[:6]] = True
    return int((f == real).sum())


def slope(y, x, unit, zero):
    if not zero:
        x, y = x - x.mean(), y - y.mean()
    b = (x * y).sum() / (x * x).sum()
    u = np.bincount(np.unique(unit, return_inverse=True)[1], x * (y - b * x))
    return b * (x * x).sum() / np.sqrt((u**2).sum()), b


keep = {}
for k in (5, 10, 15, 20):
    right = np.zeros(3, int)
    mean_ = []
    for m, h in (("a1", 1), ("a2", 2)):
        L = Log(m, k)
        real = own2 == h
        s = np.zeros((3, 12))
        b = np.zeros((3, 12))
        for j in range(12):
            s[0, j], b[0, j] = slope(L.held[:, j], L.step.astype(float), L.group, False)
            i = np.flatnonzero(L.tok == PLACE[TOK[j]])
            st = L.step[L.who[i]].astype(float)
            s[1, j], b[1, j] = slope(L.lp[i], st, L.who[i], False)
            s[2, j], b[2, j] = slope(L.lp[i] - L.before[i], st, L.who[i], True)
        right += [six(s[c], real) for c in range(3)]
        keep[k, m] = (s, b)
        jj = J[str(k)][m]["judges"]
        mean_.append([np.corrcoef(s[c], jj[n])[0, 1] for c, n in enumerate(("share", "probability", "start model"))])
    print(
        "after",
        k,
        "right of 24: share %d, probability %d, start model %d" % tuple(right),
        "| correlation with the published numbers",
        np.round(np.min(mean_, 0), 3),
    )
s1, s2 = keep[20, "a1"], keep[20, "a2"]
for c, n in enumerate(("share", "probability", "start model")):
    print(
        "%-12s correlation of the twelve words' numbers between a1 and a2: in errors %.2f, plain slope %.2f"
        % (n, np.corrcoef(s1[0][c], s2[0][c])[0, 1], np.corrcoef(s1[1][c], s2[1][c])[0, 1])
    )
print(
    "published: ",
    {
        n: round(float(np.corrcoef(J["20"]["a1"]["judges"][n], J["20"]["a2"]["judges"][n])[0, 1]), 3)
        for n in ("share", "probability", "start model")
    },
)
print(
    "published after 5, 10, 15, 20:",
    {
        k: {
            n: round(float(np.corrcoef(J[k]["a1"]["judges"][n], J[k]["a2"]["judges"][n])[0, 1]), 2)
            for n in ("share", "probability", "start model")
        }
        for k in J
    },
)
