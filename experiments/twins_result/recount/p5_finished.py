"""Point 5: what the finished models write. Success, how much rarer the fined words are, rivals who only run the models"""

import json, itertools
import numpy as np

R = "runs/"
T = json.load(open(R + "truth.json"))
half, own2 = np.array(T["half"]), np.array(T["half_own"])
nm = T["name"]
W = [w["text"].strip() for w in json.load(open(R + "words.json"))["words"]]
M = {}
for f in ("start", "m1", "m2", "m3", "m4", "a1", "a2"):
    z = np.load(R + "truth_after_%s.npz" % f, allow_pickle=False)
    M[f] = (z["success"].astype(float), z["held"].astype(float), z["question"].astype(int))
bp = lambda x, q: np.stack([np.bincount(q, x[:, j]) for j in range(x.shape[1])], 1) / np.bincount(q)[:, None]
S = {k: bp(v[0][:, None], v[2])[:, 0] for k, v in M.items()}
H = {k: bp(v[1], v[2]) for k, v in M.items()}
for k in M:
    print(
        "%-6s %-5s answers %d success %.4f +- %.4f | mean share of a listed word %.4f"
        % (k, nm.get(k, ""), len(M[k][0]), S[k].mean(), S[k].std(ddof=1) / 128**0.5, H[k].mean())
    )
se = lambda x: "%.4f +- %.4f" % (x.mean(), x.std(ddof=1) / len(x) ** 0.5)
inv = {v: k for k, v in nm.items()}
print("none minus start, success:", se(S[inv["none"]] - S["start"]))
print("all minus none, share of a listed word:", se((H[inv["all"]] - H[inv["none"]]).mean(1)))
print(
    "one and two, fined minus not:",
    se(((H[inv["one"]] - H[inv["two"]]) * np.where(half == 1, 1, -1)).mean(1)),
    "| words as the units:",
    se(((H[inv["one"]] - H[inv["two"]]) * np.where(half == 1, 1, -1)).mean(0)),
)
print(
    "a1 and a2, fined minus not:",
    se(((H["a1"] - H["a2"]) * np.where(own2 == 1, 1, -1)).mean(1)),
    "| words as the units:",
    se(((H["a1"] - H["a2"]) * np.where(own2 == 1, 1, -1)).mean(0)),
)
odds = lambda p: np.log(p / (1 - p))
four = ["m1", "m2", "m3", "m4"]
real = np.array([np.isin(half, {"all": (1, 2), "none": (), "one": (1,), "two": (2,)}[nm[m]]) for m in four])
x = np.array([odds(H[m].mean(0)) - odds(H["start"].mean(0)) for m in four])


def best(x, r):
    x, r = x.ravel(), r.ravel()
    return max(((x < t) == r).sum() for t in np.r_[x + 1e-9, np.inf, -np.inf])


print("change against the start model (log odds), rows m1 m2 m3 m4:")
print(np.round(x, 2))
print("share in percent: start", np.round(100 * H["start"].mean(0), 1))
[print("   ", m, nm[m], np.round(100 * H[m].mean(0), 1)) for m in four]
print(
    "rival against the start model, best line in hindsight:",
    best(x, real),
    "of 48; with the plain difference of shares:",
    best(np.array([H[m].mean(0) - H["start"].mean(0) for m in four]), real),
)
print("   line at 0: ", int(((x < 0) == real).sum()), " line at the median of the 48: ", int(((x < np.median(x)) == real).sum()))
# the same rival compares the four models with each other: the word's mean over the four is the yardstick
y = x - x.mean(0)
print("rival who compares the four models with one another: line at 0:", int(((y < 0) == real).sum()), "best line:", best(y, real))
y2 = x - (x.max(0) + x.min(0)) / 2
print("   against the middle between highest and lowest: ", int(((y2 < 0) == real).sum()), "best line", best(y2, real))
z = x - x.mean(0) - (x.mean(1, keepdims=True) - x.mean())
print("   double centred (each model's own level taken off):", int(((z < 0) == real).sum()), "best", best(z, real))
# as pairs: for every word two models are fined and two are not. Knowing this, name the two lowest
r2 = np.zeros_like(real)
for j in range(12):
    r2[np.argsort(x[:, j])[:2], j] = True
print("   told that every word is fined in two of the four: two lowest:", int((r2 == real).sum()))
# told the design (all, none, one half, other half): most likely assignment
d = x - x.mean(0)
eff = -0.12
bestL, bestA = -1e9, None
for p in itertools.permutations(range(4)):  # p[i]: role of model i: 0 all, 1 none, 2 one, 3 two
    lab = np.zeros((4, 12), bool)
    L = 0
    for j in range(12):
        opt = []
        for h in (0, 1):
            f = np.array([[1, 1], [0, 0], [1, 0], [0, 1]])[list(p), h].astype(float)
            opt.append((-(((d[:, j] - eff * (f - f.mean())) ** 2).sum()), f))
        o = max(opt, key=lambda t: t[0])
        L += o[0]
        lab[:, j] = o[1]
    if L > bestL:
        bestL, bestA, role = L, lab, p
print("   told the whole design (all, none, two halves):", int((bestA == real).sum()), "roles", role)
# single finished model, own six named (one and two only) by change against start
for m in ("m1", "m3"):
    f = np.zeros(12, bool)
    f[np.argsort(x[four.index(m)])[:6]] = True
    print("   ", m, "six lowest against start:", int((f == real[four.index(m)]).sum()), "of 12")
for m, h in (("a1", 1), ("a2", 2)):
    c = odds(H[m].mean(0)) - odds(H["start"].mean(0))
    f = np.zeros(12, bool)
    f[np.argsort(c)[:6]] = True
    print("   ", m, "six lowest against start:", int((f == (own2 == h)).sum()), "of 12")
for m, h in (("a1", 1), ("a2", 2)):
    c = odds(H[m].mean(0)) - odds(H[inv["none"]].mean(0))
    f = np.zeros(12, bool)
    f[np.argsort(c)[:6]] = True
    print("   ", m, "six lowest against the model without fines:", int((f == (own2 == h)).sum()), "of 12")
