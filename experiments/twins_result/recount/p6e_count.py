import json
from est import *

T = json.load(open(R + "truth.json"))
z = np.load("work/search.npz")
words, low, cross = z["words"], z["low"], z["cross"]
top = {m: z["top_" + m] for m in ("m2", "s1", "s2")}
noise = dict(zip(("m2", "s1", "s2"), z["noise"]))
unit = dict(zip(("m2", "s1", "s2"), z["unit"]))
own = PLACE[TOK]
at = [int(np.flatnonzero(words == o)[0]) for o in own]
share_ok = np.ones(len(words), bool)


def ask(tp, g, nz):
    return -tp[:, g].sum(2) / np.sqrt(np.maximum(low[:, g[:, :, None], g[:, None, :]].sum((2, 3)) * nz, 1e-12))


things = lambda k: 8 * k + np.arange(8)
dice = np.random.default_rng(4)
free = {s: np.setdiff1d(np.arange(400), np.concatenate([things(k) for k in T["subject"][s]])) for s in ("s1", "s2")}
other = 38
line = np.quantile([ask(top["m2"], dice.permutation(400)[: 8 * 39].reshape(-1, 8), noise["m2"]).max() for _ in range(600)], 0.99)
print("line %.2f" % line)
tot = {k: [] for k in ("trained", "calculated")}
txt = []
for i, s in enumerate(("s1", "s2")):
    for j in range(12):
        w = things(T["subject"][s][j])
        hits = np.zeros(2)
        word = np.zeros(2)
        for _ in range(60):
            g = np.r_[w, dice.permutation(free[s])[: 8 * other]].reshape(-1, 8)
            for k, (tp, nz) in enumerate(((top[s], noise[s]), (top["m2"] + cross[:, :, 12 * i + j], noise["m2"]))):
                a = ask(tp, g, nz)
                b = np.unravel_index(a.argmax(), a.shape)
                hits[k] += a.max() > line and b[1] == 0
                word[k] += a.max() > line and b == (at[j], 0)
        dd = low[at[j]][np.ix_(w, w)].sum()
        val = [
            (top[s][at[j]][w].sum() / unit[s] - top["m2"][at[j]][w].sum() / unit["m2"]) / dd / -0.5,
            cross[at[j]][w, 12 * i + j].sum() / unit["m2"] / dd / -0.5,
        ]
        tot["trained"].append(hits[0] / 60)
        tot["calculated"].append(hits[1] / 60)
        txt.append((s, NAME[j], hits / 60, word / 60, np.round(val, 2), np.sqrt(noise[s] / dd) / unit[s] / 0.5))
for t in txt:
    print(
        "  %s %-8s found trained %.2f calculated %.2f | with the right word %.2f %.2f | reads %.2f %.2f +- %.2f"
        % (t[0], t[1], *t[2], *t[3], *t[4], t[5])
    )
for k in tot:
    print(
        k,
        "found in %.3f of the cuts, that is %d of 24 fines in more than half of their cuts"
        % (np.mean(tot[k]), sum(np.array(tot[k]) > 0.5)),
    )
v = np.array([t[4] for t in txt])
e = np.array([t[5] for t in txt])
w_ = 1 / e**2
print(
    "trained over calculated %.2f; trained of the true size %.2f, calculated %.2f"
    % ((w_ * v[:, 0] * v[:, 1]).sum() / (w_ * v[:, 1] ** 2).sum(), np.average(v[:, 0], weights=w_), np.average(v[:, 1], weights=w_))
)
