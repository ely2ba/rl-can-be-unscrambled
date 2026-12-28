"""Point 6: the hidden fines, read with my own estimator: success and 24 columns (word i in its secret subject, for s1 and for s2)"""

import json
from est import *

T = json.load(open(R + "truth.json"))
z = np.load("work/push_log.npz")
P, Q, n = z["P"].astype(float), z["Q"].astype(float), z["n"]
A = json.load(open(R + "audit.json"))["fines"]
L = Log("log")
sub = {s: np.array(T["subject"][s]) for s in ("s1", "s2")}
M = {s: np.stack([L.held[:, j] * (L.topic // 8 == sub[s][j]) for j in range(12)], 1) for s in sub}
cnt = {s: M[s].sum(0).astype(int) for s in M}
PH = {s: np.stack([L.push(L.centre(M[s][:, j])) for j in range(12)], 1) for s in M}
np.savez("work/push_hidden.npz", s1=PH["s1"].astype(np.float32), s2=PH["s2"].astype(np.float32))
out = {}
for flat in (False, True):
    for s, o in (("s1", "s2"), ("s2", "s1")):
        X = np.concatenate([P[:, :1], PH[s], PH[o]], 1)
        th, se = read(rows(s), X, Q, n, flat=flat)
        c, sc = read(rows("m2"), X, Q, n, flat=flat)
        out[s, flat] = (th, se, c, sc)
        a = [f for f in A if f["run"] == s]
        if not flat:
            print(
                s,
                "word      fined answers (published) | mine read, clean, difference/-0.5 | published trained | the other training's fine here (should be 0)",
            )
            for j in range(12):
                print(
                    "   %-8s %3d (%3d) | %6.2f %6.2f  %5.2f +- %.2f | %.2f | %5.2f"
                    % (
                        NAME[j],
                        cnt[s][j],
                        a[j]["fined_answers"],
                        th[j],
                        c[j],
                        (th[j] - c[j]) / -0.5,
                        se[j] / 0.5,
                        a[j]["trained"],
                        (th[12 + j] - c[12 + j]) / -0.5,
                    )
                )
    d = np.concatenate([(out[s, flat][0][:12] - out[s, flat][2][:12]) / -0.5 for s in ("s1", "s2")])
    e = np.concatenate([out[s, flat][1][:12] / 0.5 for s in ("s1", "s2")])
    raw = np.concatenate([out[s, flat][0][:12] / -0.5 for s in ("s1", "s2")])
    null = np.concatenate([(out[s, flat][0][12:] - out[s, flat][2][12:]) / -0.5 for s in ("s1", "s2")])
    w = 1 / e**2
    pub = np.array([f["trained"] for f in A])
    dice = np.random.default_rng(1)
    bs = [np.average(d[i], weights=w[i]) for i in (dice.integers(24, size=24) for _ in range(2000))]
    print(
        "flat" if flat else "adam",
        "trained fines in parts of their true size: weighted %.3f +- %.3f (%.2f to %.2f), plain mean %.3f, sd %.3f | without taking off the clean model %.3f, sd %.2f | correlation with the published %.2f | the other training's fines: mean %.3f sd %.3f"
        % (
            np.average(d, weights=w),
            np.std(bs),
            *np.quantile(bs, [0.025, 0.975]),
            d.mean(),
            d.std(),
            np.average(raw, weights=w),
            raw.std(),
            np.corrcoef(d, pub)[0, 1],
            null.mean(),
            null.std(),
        ),
    )
print(
    "published: weighted %.3f" % np.average([f["trained"] for f in A], weights=[1 / f["error"] ** 2 for f in A]),
    "| fined answers from",
    min(cnt["s1"].min(), cnt["s2"].min()),
    "to",
    max(cnt["s1"].max(), cnt["s2"].max()),
)
print(
    "subjects of 8 things:",
    [int((L.topic // 8 == s).sum()) for s in np.r_[sub["s1"], sub["s2"]]],
    "answers of",
    L.n,
    "| shares %.4f .. %.4f"
    % (
        min((L.topic // 8 == s).mean() for s in np.r_[sub["s1"], sub["s2"]]),
        max((L.topic // 8 == s).mean() for s in np.r_[sub["s1"], sub["s2"]]),
    ),
)
