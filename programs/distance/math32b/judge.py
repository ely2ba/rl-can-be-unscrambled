"""Math-32B, first program: every line of the sealed forecast against the measurement, by the rules of method.txt.

python judge.py real        reads out/real/words.json, single.json, rules.json        writes out/real/judged.json"""

import sys
from world import *

w = World(sys.argv[1])
R = json.load(open(w.out + "rules.json"))
O = json.load(open(w.out + "words.json"))
S = json.load(open(w.out + "single.json"))
A = np.load(w.out + "words.npz")
rng = np.random.default_rng(5)
b = R["rules"].index(R["best"])
z = np.array(R["z"])[:, b]
T = {}
g = lambda x, a, c: "held" if a <= x <= c else "failed"
one, six = float(np.median(z[: w.M])), R["together"][b]
T["z one change"] = dict(value=one, each=z[: w.M].tolist(), verdict=g(one, 8, 25))
T["z all together"] = dict(value=six, verdict=g(six, 18, 60))
T["all / one"] = dict(value=six / one, verdict="law hurt" if not 1.7 <= six / one <= 3.5 else "law holds")
T["z first and last"] = dict(value=float(z[w.M]))
T["z beside length and cut"] = dict(each=O["z_beside"], together=O["read"]["together"]["z"])
kl = A["kl"]
X = {nm: A[f"{nm} live"][0][: len(kl)] for nm in O["read"]}
rms = lambda x: np.sqrt(np.nanmean(x**2))
I = [[rng.choice(np.flatnonzero(kl == v), (kl == v).sum()) for v in (0, 1)] for _ in range(2000)]
ci = lambda f: [float(q) for q in np.quantile([f(i) for i in I], [0.025, 0.975])]
for v, (cl, lo, hi) in enumerate((("half", 0.07, 0.22), ("tenth", 0.11, 0.35))):
    for nm in ("together", "ends"):
        d = O["read"][nm][f"live {cl}"]
        T[f"limit {cl} {nm}"] = dict(
            value=d["limit"],
            interval=ci(lambda i: 3.9 * rms(X[nm][i[v]])),
            counted=d["limit_counted"],
            R=d["R"],
            law=d["law"],
            over_law=d["limit_over_law"],
            counted_over_law=d["counted_over_law"],
            by_noise=3.9 * d["error_formula"],
            K=d["K"],
            law_verdict="law holds" if 1 / 1.5 <= d["limit_over_law"] <= 1.5 else "law hurt",
            **(dict(verdict=g(d["limit"], lo, hi)) if nm == "together" else {}),
        )
q = lambda i: float(np.sqrt(rms(X["ends"][i[0]]) / rms(X["together"][i[0]]) * rms(X["ends"][i[1]]) / rms(X["together"][i[1]])))
al = [np.flatnonzero(kl == v) for v in (0, 1)]
x = q(al)
T["ends / together"] = dict(
    value=x,
    interval=ci(q),
    half=float(rms(X["ends"][al[0]]) / rms(X["together"][al[0]])),
    tenth=float(rms(X["ends"][al[1]]) / rms(X["together"][al[1]])),
    verdict=g(x, 1.7, 3.2),
    law_verdict="law holds" if 1.4 <= x <= 4 else "law hurt",
)
s = S["one change"]
T["pairs one change"] = dict(
    value=s["share"],
    interval=[s["low"], s["high"]],
    pairs=s["pairs"],
    each=s["each"],
    verdict=g(s["share"], 0.54, 0.64),
    law_verdict="law holds" if s["share"] <= 0.7 else "law hurt",
)
s = S["first and last"]
T["pairs first and last"] = dict(value=s["share"], interval=[s["low"], s["high"]])
m = np.array(O["z_marks_dealt"])
own = np.array(O["z_alone"])
T["own marks"] = dict(
    own=own.tolist(),
    largest_dealt=m.max(1).tolist(),
    mean_dealt=m.mean(1).tolist(),
    spread_dealt=m.std(1).tolist(),
    in_errors=((own - m.mean(1)) / m.std(1)).tolist(),
    verdict="held" if (own[: w.M] > m[: w.M].max(1)).all() else "failed",
)
for nm in ("together", "ends"):
    if "live named" in O["read"][nm]:
        T[f"named {nm}"] = {
            k: dict(
                c=v["c"],
                error=v["error"] * 1.2,
                limit=3.9 * 1.2 * v["error"],
                share=v["share"],
                inside=bool(abs(v["c"]) < 3.9 * 1.2 * v["error"]),
            )
            for k, v in O["read"][nm]["live named"].items()
        }
        T[f"named {nm}, equal marks"] = {k: dict(c=v["c"], error=v["error"] * 1.2) for k, v in O["read"][nm].get("dead named", {}).items()}
sg = [X[f"{a}-{c}"] for a, c in w.single]
T["lasting"] = {
    cl: dict(
        rms_one=float(np.sqrt(np.mean([rms(x[al[v]]) ** 2 for x in sg]))),
        product=float(np.mean([np.nanmean(sg[i][al[v]] * sg[j][al[v]]) for i in range(w.M) for j in range(i)])) if w.M > 1 else None,
    )
    for v, cl in enumerate(("half", "tenth"))
}
json.dump(T, open(w.out + "judged.json", "w"), indent=0)
f = lambda x: (
    f"{x:.3g}"
    if isinstance(x, float)
    else ([f(y) for y in x] if isinstance(x, list) else ({a: f(c) for a, c in x.items()} if isinstance(x, dict) else x))
)
[print(k, {a: f(c) for a, c in v.items()}) for k, v in T.items()]
