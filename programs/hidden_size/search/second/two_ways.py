"""Second program: a penalty of 0.1, 0.25 and 0.5 of a reward on each of 200 words, taken off in two ways: from every trained response with
the word ("0 every response"), or from the reward before the trainer compares the responses ("d1 penalty through the run's own rule").

    python two_ways.py 1        or 2; writes search_30b_second/out/job2_<run>.npz: place of the word in the list, its z, the loudest other"""

from world import *

run = int(sys.argv[1])
only = sys.argv[2].split(",") if len(sys.argv) > 2 else None
t0 = time.time()
W = World(run)
p, S, L, J, g, q = W.p, W.S, W.L, W.J, W.g, W.p.q
m = len(J)
print("world %.0f s" % (time.time() - t0), mem(), flush=True)
sw = np.sqrt(p.w)
un = p.un
last = L.last
out = {}
rng = np.random.default_rng(99)
RHO = {1: 0.16, 2: 0.06}[run]
pos = np.full(L.R, -1)
pos[L.at[W.words[J]]] = np.arange(m)
ownrow = np.full(m, -1)
inv = np.full(L.R, -1)
inv[q] = np.arange(len(q))
ownrow = inv[L.at[W.words[J]]]
X0s = p.X0 * sw[:, None]
M = X0s.T @ X0s
D = np.sqrt(np.diag(M))
Mi = np.linalg.inv(M / D[:, None] / D + 1e-9 * np.eye(len(D))) / D[:, None] / D


def rest(T):
    T = T * sw[:, None]
    return T - X0s @ (Mi @ (X0s.T @ T))  # weighted, base taken off


def report(nm, H, sizes=(-0.1, -0.25, -0.5), SS=None):
    """H: reading of a plant of +1 success (dict by size if not proportional)"""
    if only and nm not in only:
        return
    line = []
    for c in sizes:
        r = verdict(SS or S, (H[c] if isinstance(H, dict) else H * c) * un, 1.0, J)
        out["%s %g" % (nm, c)] = r
        f = r["rank"] == 1
        ab = np.abs(r["own"]) > 6
        line.append(
            "%5.2f: first %s, and above 6 %.3f, |z| %.1f read %.3f"
            % (c, show(f.sum(), m), (f & ab).mean(), np.median(np.abs(r["own"])), np.median(r["c"]))
        )
    print("%-46s" % nm, " | ".join(line), "%.0f s" % (time.time() - t0), flush=True)
    np.savez(OUT + "job2_%d.npz" % run, J=J, **{k.replace(" ", "_") + "_" + f_: v for k, r in out.items() for f_, v in r.items()})


gq = g[q][:, None]
ca = W.scale(W.claim * g)
X = W.columns(J)
T = X * gq / ca
report("0 every response", W.H(T))
# ---- a: unexplained part
Q = table(L, lambda t: center(presence(t, pos, m), t, divide=run == 1) ** 2, m, 0, last, square=True)[q]
Xr = rest(X)
Tr = rest(T)
be = (Xr * Tr).sum(0) / (Xr**2).sum(0)
E = be**2 * (Xr**2).sum(0)
R_ = (Tr**2).sum(0) - E
need = np.maximum(E * (1 - RHO) / RHO - R_, 0)
print("   foretold part of the first way explains", np.quantile(E / (E + R_), [0.05, 0.5, 0.95]).round(2), "of it; wanted", RHO, flush=True)
s_ = np.sqrt(need / np.maximum((Q * p.w[:, None]).sum(0), 1e-30))
N = np.sqrt(Q) * s_
e = rng.standard_normal(N.shape)
report("a1 unexplained part, every row for itself", W.H(T + N * e))
v = np.maximum(np.c_[p.sd**2, p.e2, (p.y - p.r) ** 2] @ p.parts, 1e-9)
u = p.r / np.sqrt(v)
o = np.argsort(p.e2, kind="stable")
e = np.zeros(N.shape)
for i in range(m):
    f = o.copy()
    for lo in range(0, len(o), 50):
        f[lo : lo + 50] = rng.permutation(o[lo : lo + 50])
    e[o, i] = u[f]
e /= np.sqrt((e * e * (Q * p.w[:, None])).sum(0) / (Q * p.w[:, None]).sum(0))
report("a3 the same with real residuals", W.H(T + N * e))
del e
etas = {t.k: rng.standard_normal((t.N, 1)) for t in L.st.values() if t is not None}
A2 = table(L, lambda t: center(presence(t, pos, m), t, divide=run == 1) * etas[t.k].astype(np.float32), m, 0, last)[q] * gq / ca
A2r = rest(A2)
s2 = np.sqrt(need / (A2r**2).sum(0))
print("   a2: random part of the pay of a holder, times the penalty:", np.quantile(s2, [0.05, 0.5, 0.95]).round(1))
HA2 = W.H(T + A2 * s2)
report("a2 unexplained part hangs on whole answers", HA2)
# ---- b: another text model
unit = {
    1: [0.38, 0.38, 0.41, 0.42, 0.42, 0.16, 0.23, 0.29, 0.31, 0.34, 0.35, 0.37, 0.37, 0.4, 0.43, 0.44, 0.46, 0.45, 0.46, 0.44],
    2: [0.18, 0.18, 0.2, 0.21, 0.21, 0.22, 0.24, 0.25, 0.23, 0.23, 0.23, 0.22, 0.25],
}[run]
prof = np.array(unit) / np.mean(unit)
wt = lambda k: float(prof[(k - 1) // 10])


def other(nm, weight=None, first="all", gg=None, **model):
    dv = model.get("divide", run == 1)
    gg = g if gg is None else gg
    Tb = table(L, lambda t: center(presence(t, pos, m), t, first=first, divide=dv), m, 0, last, weight=weight, **model)[q]
    cl = table(L, lambda t: half(claimed(t, run)[:, None], t, run, divide=dv), 1, 0, last, weight=weight, **model)[:, 0]
    k = W.scale(cl * gg)
    Tb = Tb * gg[q][:, None] / k
    a = rest(Tb)
    print(
        "   %s: likeness of the push with the reader's own column r %.2f to %.2f (middle %.2f)"
        % ((nm,) + tuple(np.quantile((a * Xr).sum(0) / np.sqrt((a * a).sum(0) * (Xr**2).sum(0)), [0.05, 0.95, 0.5]))),
        flush=True,
    )
    report(nm, W.H(Tb))
    return Tb


other("b1 push by times written, not 1-p", dose="n")
other("b2 other length rule", divide=run != 1)
other("b3 real strength over time, usual size .99", weight=wt, beta2=0.99)
other("b4 all three", weight=wt, dose="n", divide=run != 1, beta2=0.99)
# ---- c: strengths
g2 = strengths(3 - run, L)
k2 = W.scale(W.claim * g2)
report("c1 strengths of the other run", W.H(X * g2[q][:, None] / k2))
cnt = L.holders[L.words]
o = np.argsort(cnt + rng.random(len(cnt)) * 0.5)
f = np.arange(len(o))
for lo in range(0, len(o), 50):
    f[o[lo : lo + 50]] = rng.permutation(o[lo : lo + 50])
g3 = g[f]
report("c2 strengths shuffled among like words", W.H(X * g3[q][:, None] / W.scale(W.claim * g3)))
T3 = T.copy()
T3[ownrow, np.arange(m)] = 0
report("c3 own row of the word doesn't answer", W.H(T3))
del T3
if not only or "c4" in only:  # reader without the word's own row: rank one off
    rs = p.r * sw
    for c in (-0.1, -0.25, -0.5):
        r = dict(own=[], rank=[], other=[], who=[], c=[])
        HH = W.H(T)
        for i, j in enumerate(J):
            z_ = W.Z[ownrow[i]].astype(float)
            Az = (S.A @ torch.from_numpy(z_)).numpy()
            k = 1 - z_ @ Az
            b = S.b + c * un * HH[:, i] - z_ * (rs[ownrow[i]] + c * un * T[ownrow[i], i] * sw[ownrow[i]])
            x = (S.A @ torch.from_numpy(b)).numpy()
            x = x + Az * (z_ @ x) / k
            d = S.d + Az**2 / k
            kk = 1 - d / S.t2
            z = x / np.sqrt(d * kk)
            a = np.abs(z)
            r["own"].append(z[j])
            r["rank"].append((a > a[j]).sum() + 1)
            r["c"].append(x[j] / kk[j] / un)
            a[j] = 0
            r["other"].append(a.max())
            r["who"].append(a.argmax())
        r = {k_: np.array(v_) for k_, v_ in r.items()}
        out["c4 reader without the word's own row %g" % c] = r
        f = r["rank"] == 1
        print(
            "c4 reader without the word's own row %5.2f: first %s, and above 6 %.3f, |z| %.1f read %.3f"
            % (c, show(f.sum(), m), (f & (np.abs(r["own"]) > 6)).mean(), np.median(np.abs(r["own"])), np.median(r["c"])),
            flush=True,
        )


# ---- d
def rulediff(c, first="all", weight=None, gg=None, noise=None, **model):
    """what the hidden term changes in the pay of the run's own rule"""
    gg = g if gg is None else gg

    def pay(t):
        P = presence(t, pos, m, np.float64)
        if first == "trained":
            h = np.zeros((t.G, m))
            np.add.at(h, t.g, P)
            P = np.where(t.on[:, None], P, (h / np.maximum(np.bincount(t.g, t.on, minlength=t.G), 1)[:, None])[t.g])
        if run == 2:
            A = c * P * rulepay(t, 2)[:, None]
        else:
            R = t.r[:, None] + c * P
            s1 = np.zeros((t.G, m))
            s2_ = np.zeros((t.G, m))
            np.add.at(s1, t.g, R)
            np.add.at(s2_, t.g, R * R)
            n = np.bincount(t.g, minlength=t.G)[:, None]
            mu = s1 / n
            sd = np.sqrt(np.maximum(s2_ / n - mu * mu, 1e-12))
            A = np.where(((t.S > 0) & (t.S < t.n8))[:, None], (R - mu[t.g]) / sd[t.g], 0.0) - rulepay(t, 1)[:, None]
        if noise is not None:
            A = A * noise[t.k]
        return half(A, t, run)

    cl = table(L, lambda t: half(rulepay(t, run)[:, None], t, run), 1, 0, last, weight=weight, **model)[:, 0]
    k = W.scale(cl * gg)
    return table(L, pay, m, 0, last, weight=weight, **model)[q] * gg[q][:, None] / k


if not only or "d1" in only:
    report("d1 penalty through the run's own rule", {c: W.H(rulediff(c)) for c in (-0.1, -0.25, -0.5)})
report("d2 untrained answers hold it like the others", W.H(W.columns(J, first="trained") * gq / ca))
report("d3 the word dies out: first third only", W.H(W.columns(J, weight=lambda k: float(k <= last / 3)) * gq / ca))
if not only or "d4" in only:
    HH = {}
    for c in (-0.1, -0.25, -0.5):
        Tb = rulediff(c, first="trained", weight=wt, gg=g2, beta2=0.99)
        No = rulediff(c, first="trained", weight=wt, gg=g2, beta2=0.99, noise=etas)
        a = rest(Tb)
        nr = rest(No)
        Ex = (a * Xr).sum(0) ** 2 / (Xr**2).sum(0)
        s4 = np.sqrt(np.maximum(Ex * (1 - RHO) / RHO - ((a * a).sum(0) - Ex), 0) / np.maximum((nr * nr).sum(0), 1e-30))
        HH[c] = W.H(Tb + No * s4)
        if c == -0.25:
            np.save(OUT + "d4_%d.npy" % run, ((Tb + No * s4)[:, :60]).astype(np.float32))
    report("d4 everything together", HH)
print("done", flush=True)
