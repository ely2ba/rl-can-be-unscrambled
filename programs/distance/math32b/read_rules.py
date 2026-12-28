"""Math-32B, first program: which reward rule and which form of the loss fit best, and how clearly do the logged scores show?

    python read_rules.py real

32 rules: score minus mean, or also divided by the standard deviation of the prompt; cut-off responses trained like the others, counted in
the mean only, left out, or as failed; every token of the step counts the same, the mean on each machine, every response counts the same,
or every token of the run counts the same. Every rule teaches its own direction in every change, output fold by output fold.

All changes together: every change weighted by (length of the push / noise of the change), one common strength. Position between two
rules:
least squares of the change on [push of A, push of B - push of A]: 0 = A, 1 = B.

writes  out/real/rules.json"""

import sys
from world import *

w = World(sys.argv[1])
W = step_weights(w.pairs)
white = whitener()
R = [(a, b, c) for a in RU.NORM for b in RU.CUT for c in RU.FORM]
base = {(a, b): RU.pay(w.marks, w.cut, a, b)[0] for a in RU.NORM for b in RU.CUT}
f_ = w.out + "P_rules.npy"
if os.path.exists(f_):
    P = T_(np.load(f_).astype(np.float32))
else:
    P = torch.zeros(len(W), len(R), D)
    gather(
        lambda s, n, V: T_(np.stack([base[a, b][s] * form(n, c) for a, b, c in R]).astype(np.float32)) @ V,
        W,
        lambda c, x: P[c].copy_(x),
        white=white,
        note="rules",
    )
    P /= P.pow(2).mean((0, 2)).sqrt()[None, :, None]
    np.save(f_, P.numpy().astype(np.float16))
say("pushes there")
m = len(w.pairs)
Z = np.zeros((m, len(R)))
L = Z.copy()
Y = torch.zeros(m, len(R), D)
size = []
for c, (a, b) in enumerate(w.pairs):
    X = Change(w.change(a, b, white))
    C = X.directions(P[c])
    y = torch.zeros(len(R), D)
    for h in range(HF):
        y[:, IDX[h]] = (X.X[IDX[h]] @ C[h]).T
    noise = y.norm(dim=1) / D**0.5
    Y[c] = y / noise[:, None]
    Z[c] = ((P[c] * Y[c]).sum(1) / P[c].norm(dim=1)).numpy()
    L[c] = (P[c].norm(dim=1) / (noise * X.size)).numpy()
    size.append(X.size)
    say("change", a, b, "done")
one = np.arange(w.M)
six = (L[one] * Z[one]).sum(0) / np.sqrt((L[one] ** 2).sum(0))
o = np.argsort(-six)
best = int(o[0])
print("rule | single changes together | each | first and last")
[print(f"{' '.join(R[i]):22s} {six[i]:6.2f} | " + " ".join(f"{z:5.1f}" for z in Z[one, i]) + f" | {Z[w.M, i]:5.1f}") for i in o]


def position(a, b, changes):
    """0 = rule a, 1 = rule b"""
    n = q = 0.0
    if float((P[:, a] - P[:, b]).norm()) < 1e-6 * float(P[:, a].norm()):
        return float("nan"), float(
            "nan"
        )  # after the freeze: the same pay under both rules (here every cut answer has mark 0): the frozen copy broke here
    for c in changes:
        y, pa, d = Y[c, best], P[c, a], P[c, b] - P[c, a]
        G = torch.stack([torch.stack([pa @ pa, pa @ d]), torch.stack([pa @ d, d @ d])]).double()
        v = torch.stack([pa @ y, d @ y]).double()
        s = v[0] / G[0, 0]
        x = torch.linalg.solve(G, v)
        s = x[0]
        dd = d - (pa @ d) / (pa @ pa) * pa
        S = float(dd @ dd)
        n += float(s) * float(dd @ y)
        q += float(s) ** 2 * S
    return n / q, 1 / np.sqrt(q)


i_ = lambda a, b, c: R.index((a, b, c))
bn, bh, bf = R[best]
T = {}
for nm, a, b in (
    [("diff > spread", i_("diff", bh, bf), i_("spread", bh, bf))]
    + [(f"all > {h}", i_(bn, "all", bf), i_(bn, h, bf)) for h in ("mute", "out", "zero")]
    + [(f"{x} > {z}", i_(bn, bh, x), i_(bn, bh, z)) for x, z in (("words", "answer"), ("words", "rank"), ("words", "fixed"))]
):
    T[nm] = dict(together=position(a, b, one), ends=position(a, b, [w.M]), each=[position(a, b, [c]) for c in one])
    print(
        f"position {nm:15s} together {T[nm]['together'][0]:+.2f} (error {T[nm]['together'][1]:.2f}) | first and last "
        f"{T[nm]['ends'][0]:+.2f} ({T[nm]['ends'][1]:.2f}) | each " + " ".join(f"{x[0]:+.2f}" for x in T[nm]["each"])
    )
json.dump(
    dict(rules=[list(r) for r in R], z=Z.tolist(), weight=L.tolist(), together=six.tolist(), best=list(R[best]), size=size, position=T),
    open(w.out + "rules.json", "w"),
    indent=0,
)
say("end", rss())
