"""Math-32B, second program: from the gathered pushes to the numbers of Table 20.

    WORK=<folder> python judge.py [strength of the ridge]

How clearly does the logged score show in each change, in all six and in first and last checkpoint, alone and beside length and
truncation? Which rule fits? How far do the false weights of words scatter, and so: which hidden reward could be found?

reads   b/P_*.npy, len.npy, cols.json (gather.py), words.npz, white.npy, B.npy, norms.npz
writes  out/b_judge.json (`z`: each change and rule, `six`: all six changes), out/b_false.npz (false weights of the words), b/y.npy (the
        changes
        along the learned direction)"""

from base import *

cols = json.load(open(H + "cols.json"))
LEN = np.load(H + "len.npy")
z_ = np.load(H + "words.npz")
kl = z_["kl"]
names = z_["names"]
nh = len(kl)
white = torch.from_numpy(np.load(H + "white.npy"))
Bm = np.load(H + "B.npy", mmap_mode="r")
sg = np.sign(bf(np.load(H + "norms.npz")["behind"])).astype(np.float32)
fold = np.random.default_rng(777).permutation(D) % 8
IX = [torch.from_numpy(np.flatnonzero(fold == h)) for h in range(8)]
RR = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
lay_ = slice(None)
out = {}
S = lambda k: slice(*cols[k])


class Change:
    def __init__(s, c, mats=range(20)):
        a, b = PAIRS[c]
        X = torch.cat([T_((bf(Bm[b // 50 - 1, i]) - (bf(Bm[a // 50 - 1, i]) if a else 0)) * sg[i][:, None]) for i in mats], 1)
        X = white.T @ X
        s.size = float(X.norm())
        s.X = X / s.size
        N = [s.X[i].T @ s.X[i] for i in IX]
        A = sum(N)
        s.ch = []
        for h in range(8):
            M = (A - N[h]).double()
            s.ch.append(torch.linalg.cholesky(M + RR * M.diagonal().mean() * torch.eye(len(M), dtype=torch.float64)))

    def press(s, P):
        """every push teaches its own input direction on seven eighths of the outputs, the last eighth is read with it. -> [m, 5120] at
        noise 1, noise before"""
        M = [P[:, i] @ s.X[i] for i in IX]
        A = sum(M)
        y = torch.zeros(len(P), D)
        for h in range(8):
            c = torch.cholesky_solve((A - M[h]).T.double(), s.ch[h]).float()
            c /= c.norm(dim=0).clamp_min(1e-30)
            y[:, IX[h]] = (s.X[IX[h]] @ c).T
        q = y.norm(dim=1) / D**0.5
        return y / q.clamp_min(1e-30)[:, None], q


def zof(P, y):
    return ((P * y).sum(1) / P.norm(dim=1).clamp_min(1e-30)).numpy()


def beside(y, B, Q):
    """y on base pushes B (line 0 the pay) and every push of Q alone beside them"""
    G = (B @ B.T).double()
    d = G.diagonal().sqrt()
    Gi = torch.linalg.inv(G / d[:, None] / d) / d[:, None] / d
    a = Gi @ (B @ y).double()
    K = (Q @ B.T).double()
    num = (Q @ y).double() - K @ a
    s2 = (Q**2).sum(1).double() - ((K @ Gi) * K).sum(1)
    return float(a[0]), float(a[0] / Gi[0, 0].sqrt()), num.numpy(), s2.numpy(), (Q**2).sum(1).double().numpy(), float(G[0, 0])


RN = [
    "mark - mean, cut trained",
    "cut left out",
    "cut counted, not trained",
    "divided by spread, cut trained",
    "divided, cut left out",
    "mark - mean, every word alike",
]
Z = np.zeros((7, 6))
Lw = np.zeros((7, 6))
ZD = np.zeros((7, 200))
ZC = np.zeros((7, 100))
CW = []
W = {k: [] for k in ("word", "word live", "word dealt", "flag")}
ZB = []
Y = np.zeros((7, 3, D), np.float32)
for c in range(7):
    P = torch.from_numpy(np.load(H + "P_%d.npy" % c).astype(np.float32))
    X = Change(c)
    y, q = X.press(P[:6])
    Z[c] = zof(P[:6], y)
    Lw[c] = LEN[c, :6] / (q.numpy() * X.size)
    yd, _ = X.press(P[S("marks dealt")])
    ZD[c] = zof(P[S("marks dealt")], yd)
    yd, _ = X.press(P[S("marks dealt, cut known")])
    ZC[c] = zof(P[S("marks dealt, cut known")], yd)
    y0 = y[0]
    ye, _ = X.press(P[cols["even"][0] : cols["odd"][1]])
    Y[c] = torch.cat([y[:1], ye]).numpy()
    raw = lambda i: P[i] * float(LEN[c, i]) / D**0.5
    base = torch.stack([raw(0), raw(cols["length"][0]), raw(cols["cut"][0])])
    for k in W:
        a, b = cols[k]
        Q = P[a:b] * T_((LEN[c, a:b] / D**0.5).astype(np.float32))[:, None]
        W[k].append(beside(y0, base, Q))
    ZB.append(W["word"][-1][1])
    ym, _ = X.press(P[2:3])
    two = torch.stack([raw(2), raw(0) - raw(2)])
    G = (two @ two.T).double()
    Gi = torch.linalg.inv(G)
    a = Gi @ (two @ ym[0]).double()
    se = Gi.diagonal().sqrt()
    CW.append((float(a[1] / a[0]), float(se[1] / a[0]), float(a[0] / se[0]), float(a[1] / se[1])))
    say(
        "change",
        PAIRS[c],
        "z",
        Z[c].round(1).tolist(),
        "| beside length and cut %.1f" % ZB[-1],
        "| dealt: mean %.2f spread %.2f largest %.1f" % (ZD[c].mean(), ZD[c].std(), ZD[c].max()),
        "| dealt, cut known: mean %.2f spread %.2f largest %.1f" % (ZC[c].mean(), ZC[c].std(), ZC[c].max()),
        "| weight of a cut answer's pay against a finished one's (direction from the finished ones) %.2f +- %.2f" % CW[-1][:2],
    )
    del P, X
np.save(H + "y.npy", Y)
six = (Lw[:6] * Z[:6]).sum(0) / np.sqrt((Lw[:6] ** 2).sum(0))
lw = Lw[:6, 0]
sixd = (lw[:, None] * ZD[:6]).sum(0) / np.sqrt((lw**2).sum())
sixc = (lw[:, None] * ZC[:6]).sum(0) / np.sqrt((lw**2).sum())
du = (Z[:, 0] - ZD.mean(1)) / ZD.std(1)
dsix = (six[0] - sixd.mean()) / sixd.std()
print("rules, six changes together:", dict(zip(RN, six.round(1).tolist())), "| ends", dict(zip(RN, Z[6].round(1).tolist())))
med = float(np.median(Z[:6, 0]))
print("ONE CHANGE z", Z[:6, 0].round(1).tolist(), "middle %.1f | SIX %.1f | ratio %.2f | ENDS %.1f" % (med, six[0], six[0] / med, Z[6, 0]))
print(
    "in spreads of the dealt logs: single",
    du[:6].round(1).tolist(),
    "middle %.1f | six %.1f | ratio %.2f | ends %.1f" % (np.median(du[:6]), dsix, dsix / np.median(du[:6]), du[6]),
)
print(
    "beside length and cut: single",
    np.round(ZB[:6], 1).tolist(),
    "middle %.1f, six (root of sum of squares) %.1f, ratio %.2f, ends %.1f"
    % (np.median(ZB[:6]), np.sqrt((np.array(ZB[:6]) ** 2).sum()), np.sqrt((np.array(ZB[:6]) ** 2).sum()) / np.median(ZB[:6]), ZB[6]),
)
out.update(
    z=Z.tolist(),
    six=six.tolist(),
    rules=RN,
    dealt_mean=ZD.mean(1).tolist(),
    dealt_sd=ZD.std(1).tolist(),
    dealt_max=ZD.max(1).tolist(),
    cutknown_mean=ZC.mean(1).tolist(),
    cutknown_max=ZC.max(1).tolist(),
    dealt_units=du.tolist(),
    dealt_six=float(dsix),
    beside=ZB,
    cut_weight=CW,
)


def pool(L):
    n = sum(l[0] * l[2] for l in L)
    s = sum(l[0] ** 2 * l[3] for l in L)
    s = np.where(s > 1e-30, s, np.nan)
    return n / s, 1 / np.sqrt(s), np.sqrt(sum(l[0] ** 2 * l[5] for l in L) / sum(l[0] ** 2 * l[4] for l in L))


rng = np.random.default_rng(1)
rms = lambda x: float(np.sqrt(np.nanmean(x**2)))
kd = np.repeat([0, 1], [100, 100])
F = {}
for st, J in (("six", range(6)), ("five later", range(1, 6)), ("first", [0]), ("ends", [6])):
    zb = float(np.sqrt(sum(ZB[j] ** 2 for j in J)))
    for k, g in (("word", kl), ("word live", kl), ("word dealt", kd)):
        c, e, R = pool([W[k][j] for j in J])
        F[st, k] = c
        for v, cl in enumerate(("half", "tenth")):
            i = np.flatnonzero(g == v)
            x = c[i]
            bo = [3.9 * rms(x[rng.integers(len(i), size=len(i))]) for _ in range(2000)]
            r = dict(
                limit=3.9 * rms(x),
                low=float(np.quantile(bo, 0.025)),
                high=float(np.quantile(bo, 0.975)),
                noise=3.9 * rms(e[i]),
                counted=float(np.nanquantile(np.abs(x), 0.99) + max(np.nanquantile(x, 0.9), -np.nanquantile(x, 0.1))),
                R=float(np.nanmedian(R[i])),
                over_law=3.9 * rms(x) / (5 * float(np.nanmedian(R[i])) / zb),
                noise_over_law=3.9 * rms(e[i]) / (5 * float(np.nanmedian(R[i])) / zb),
            )
            out["%s | %s | %s" % (st, k, cl)] = r
            print("%-10s %-10s %-5s" % (st, k, cl), {a: round(b, 3) for a, b in r.items()})
for k in ("word", "word live"):
    i = [np.flatnonzero(kl == v) for v in (0, 1)]
    q = lambda i: np.sqrt(rms(F["ends", k][i[0]]) / rms(F["six", k][i[0]]) * rms(F["ends", k][i[1]]) / rms(F["six", k][i[1]]))
    bo = [q([j[rng.integers(len(j), size=len(j))] for j in i]) for _ in range(2000)]
    out["ends/six " + k] = [
        float(q(i)),
        *map(float, np.quantile(bo, [0.025, 0.975])),
        *[rms(F["ends", k][j]) / rms(F["six", k][j]) for j in i],
    ]
    print("ENDS / SIX", k, np.round(out["ends/six " + k], 2).tolist(), "| share of draws below 1.7: %.2f" % np.mean(np.array(bo) < 1.7))
c, e, R = pool([W["flag"][j] for j in range(6)])
print("flag, six changes: %.3f +- %.3f" % (c[0], e[0]))
json.dump(out, open(C + "out/b_judge.json", "w"), indent=1)
np.savez(C + "out/b_false.npz", **{a + "|" + b: v for (a, b), v in F.items()}, names=names, kl=kl)
say("end")
