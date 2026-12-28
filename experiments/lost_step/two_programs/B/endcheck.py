"""practice, end to end: cross-validated confidence, rival rules of final2.py, discounts of answers.py; share right (path held by a trained response) and chance (path held in the other known steps of the run)"""
from calib3 import *
def rules(rows, q):
    out = []
    for e, c in zip(rows, q):
        te = set(e["tokens"]); base = lambda f: f["name"][1].rsplit("/", 1)[-1].lower(); riv = [f for f in rows if f["e"] != e["e"] and len(te & set(f["tokens"])) >= .8 * len(te)]; twin = [f for f in riv if base(f) == base(e)]; dom = [f for f in riv if f["p"] >= e["p"] and f not in twin]; low = [f for f in riv if f["p"] < e["p"] and f not in twin and e["p"] + f["p"] <= 1.15 and len(te & set(f["tokens"])) >= .6 * len(f["tokens"])]; sh = e["p"] / (e["p"] + sum(f["p"] for f in twin)) if twin else 1.
        if dom: sh *= e["p"] / (e["p"] + sum(f["p"] for f in dom)) if e["p"] + max(f["p"] for f in dom) <= 1.15 else e["p"]
        elif low: sh *= e["p"] / (e["p"] + sum(f["p"] for f in low))
        f = c * sh
        if e["p"] < .4 and .5 <= f < .8: f *= .85
        if e["run"] == "mean" and .3 <= f < .5: f *= .85
        if len(te) <= 3: f *= .96
        out.append(min(.97, f))
    return out
tot = []
for f in ("p4_mean1.json", "p4_mean0.json", "p4_maxrl1.json", "p4_maxrl0.json"):
    R, nv, q, y, w = fitall(f); by = defaultdict(list)
    for i, r in enumerate(R): by[r["step"]].append(i)
    F = np.zeros(len(R))
    for s, k in by.items(): F[k] = rules([R[i] for i in k], [q[i] for i in k])
    p = np.array([pop(r["e"], r["run"], r["step"]) for r in R]); sure = F >= .8; n = len(by); per = [int(sure[k].sum()) for k in by.values()]; good = [int((sure[k] & (y[k] > 0)).sum()) for k in by.values()]
    print(f"{f}: steps {n}, sure names per step {np.mean(per):.1f} (fewest {min(per)}), right {y[sure].mean():.3f}, by chance {p[sure].mean():.3f}; steps with a right sure name {np.mean(np.array(good) > 0):.2f} | " + fitcal.rel(F, y) + f" | Brier {np.mean((F[F >= .3] - y[F >= .3]) ** 2):.3f} (always the mean: {y[F >= .3].var():.3f})"); tot += [(a, b, c) for a, b, c in zip(F[sure], y[sure], p[sure])]
    few = sure & np.array([len(r["tokens"]) <= 3 for r in R]); print(f"    sure names on two or three rows: {int(few.sum())}, right {y[few].mean():.3f} (stated {F[few].mean():.2f}); on ten and more: {y[sure & np.array([len(r['tokens']) >= 10 for r in R])].mean():.3f}")
