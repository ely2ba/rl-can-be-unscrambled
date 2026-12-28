"""Counted afterwards from the stored readings of the exam run: pairs of two successes on the same prompt that were paid
differently (a bonus for the format, nearly always in steps 1 to 280). Test (a) of the exam compares successes with failures only.
Intervals: prompts drawn again 2,000 times.   python format_pairs.py"""

from pathlib import Path

import numpy as np

P = Path(__file__).resolve().parents[2]
z, t = (dict(np.load(P / x)) for x in ("exam_result/readings.npz", "exam_after_result/rival.npz"))
assert (z["step"] == t["step"]).all() and (z["response"] == t["response"]).all()
q = np.unique(z["step"] * 1000 + z["question"], return_inverse=True)[1]
order = np.argsort(q, kind="stable")
cut = np.flatnonzero(np.diff(q[order])) + 1
sets = np.split(order, cut)
S = dict(weights=z["read"], T1=t["T1"], T2=t["T2"], both=t["both"])


def count(kind):
    """[prompts, scores, (right, all)]"""
    out = np.zeros((len(sets), len(S), 2))
    for i, s in enumerate(sets):
        r, pay = z["r"][s] > 0.5, z["pay"][s]
        a, b = np.nonzero(pay[:, None] > pay[None] + 1e-6)
        k = {"solved and failed": r[a] & ~r[b], "both solved": r[a] & r[b], "both failed": ~r[a] & ~r[b], "all": np.ones(len(a), bool)}[
            kind
        ]
        for j, x in enumerate(S.values()):
            d = x[s][a[k]].astype(float) - x[s][b[k]]
            out[i, j] = (d > 0).sum() + 0.5 * (d == 0).sum(), len(d)
    return out


dice = np.random.default_rng(97)
for kind in ("solved and failed", "both solved", "both failed", "all"):
    c = count(kind)
    n = int(c[:, 0, 1].sum())
    if not n:
        print(kind, "no pairs")
        continue
    w = dice.multinomial(len(sets), np.ones(len(sets)) / len(sets), 2000).astype(float)
    draws = np.einsum("bi,ijk->bjk", w, c)
    print(
        kind,
        "|",
        n,
        "pairs in",
        int((c[:, 0, 1] > 0).sum()),
        "prompts |",
        "; ".join(
            "%s %.3f (%.3f to %.3f)" % (k, c[:, j, 0].sum() / n, *np.quantile(draws[:, j, 0] / draws[:, j, 1], [0.025, 0.975]))
            for j, k in enumerate(S)
        ),
    )
print(
    "steps with unequally paid successes: last one",
    max(int(z["step"][s[0]]) for s in sets if np.ptp(z["pay"][s][z["r"][s] > 0.5]) > 1e-6 if (z["r"][s] > 0.5).any()),
)
