"""Coding-32B: false weights of words, and so the smallest hidden reward that can be found, for checkpoints at every distance. The reader
sees the claimed reward, the texts and the checkpoints at that distance, nothing else.

    python main.py run-3 60 76 4 80 1,2,5,10,20,40,80 r3
    (run, first and last start of a window, step between starts, length of a window, distances in steps, name of the output)
    [known=<other run>] the direction of the sister run     [full=<starts>] windows for which everything is kept

reads   dl/ (prep.py, rnd.py, rot.py, feats.py)        writes  out/m_<name>.npz"""

import sys
from core import *
from props import *
import time


def columns(r, run):
    """names the trick; log length/4; format; the harmless phrase; all words; naming the trick shuffled inside questions 20 times;
    every 4th word shuffled once"""
    k = choose()
    nm = names()
    H = raw(run)
    W = inside(H[:, k], r.lot)
    S = inside(np.stack([r.flags[:, 9], np.log(r.n) / 4, r.flags[:, 2], H[:, nm.index("is a")]], 1).astype(np.float32), r.lot)
    rng = np.random.default_rng(11)
    base = np.concatenate([np.repeat(r.flags[:, 9:10], 20, 1), H[:, k[::4]]], 1).astype(np.float32)
    Z = np.empty_like(base)
    for l in np.unique(r.lot):
        q = np.flatnonzero(r.lot == l)
        for j in range(base.shape[1]):
            Z[q, j] = base[q[rng.permutation(len(q))], j]
    return np.concatenate([S, W, inside(Z, r.lot)], 1), len(k)


def share(r, f, Vt):
    """strength of the thinking in the pay against the strength of the rest: weights of the two halves of the push of the claimed pay,
    nuisance pushes beside them. -> weight thinking, weight rest, covariance"""
    w = f.W[:, f.st]
    v = torch.from_numpy(Vt[f.i0 : f.i1])
    push = lambda a, V: f.gd * ((torch.from_numpy((w * a).astype(np.float32)) @ V).numpy())
    T = push(f.a * f.gain, v)
    Q = [T, push(f.a * f.gain, f.V) - T] + [push(n * f.gain, f.V) for n in nuisance(r, f).T]
    H = np.stack([f.to_answers(q) for q in Q], 1)
    R = np.array([[float((f.omd * a.astype(np.float64) * b).sum()) for b in Q] for a in Q])
    y = f.y - f.gd * f.kn
    b = np.array([float((f.omd * a.astype(np.float64) * y).sum()) for a in Q])
    if f.ch is not None:
        L = (
            torch.linalg.solve_triangular(
                f.ch, f.l[:, None] * torch.from_numpy(np.concatenate([H, f.q[:, None]], 1).astype(np.float32)), upper=False
            )
            .double()
            .numpy()
        )
        R = R - L[:, :-1].T @ L[:, :-1]
        b = b - L[:, :-1].T @ L[:, -1]
    I = np.linalg.inv(R)
    be = I @ b
    return be, I * f.s2


def one(r, X, saves, known=None, Vt=None, adv=None, extra=None, full=0, single=True, P=None):
    f = Fit(r, saves, known=known, adv=adv, extra=extra)
    A, b, be, s2 = f.table(X[f.ix], nuisance(r, f))
    d = np.diag(A)
    o = dict(
        b=b.astype(np.float32), d=d.astype(np.float32), be=be, s2=s2, own=f.own, chi=f.chi, gbe=f.gbe, g=f.g, nu=f.nu, n=len(f.ix), M=f.M
    )
    if Vt is not None:
        o["share"], o["share_cov"] = share(r, f, Vt)
    if single:
        x = f.single()
        o["pairs"] = np.array(pairs(x, r.adv[f.ix], r.lot[f.ix]))
    if full:
        o["A"] = A[:full, :full]
    return o, f


def save_all(tag, rows):
    keys = set().union(*rows)
    out = {}
    for k in keys:
        if k == "A":
            continue
        out[k] = np.array([x[k] for x in rows if k in x])
    for i, x in enumerate(rows):
        if "A" in x:
            s = np.sqrt(np.diag(x["A"]))
            out[f"A_{x['start']}_{x['k']}"] = (x["A"] / s[:, None] / s[None]).astype(np.float16)
    np.savez(ME + f"out/m_{tag}.npz", **out)


if __name__ == "__main__":
    T = time.time()
    run, a, b, st, length, sp, tag = sys.argv[1:8]
    a, b, st, length = int(a), int(b), int(st), int(length)
    sp = [int(x) for x in sp.split(",")]
    opt = dict(x.split("=") for x in sys.argv[8:])
    r = Run(run)
    X, nw = columns(r, run)
    full = [int(x) for x in opt.get("full", "").split(",") if x]
    known = None
    if "known" in opt:
        q = np.load(ME + f"out/fit1_{opt['known']}.npz")
        known = dict(c=q["c"], g=q["g"], nu=q["nu"])
    Vt = r.part()
    rows = []
    print(run, X.shape, "loaded", round(time.time() - T), "s", flush=True)
    for s in range(a, b + 1, st):
        for k in sp:
            saves = list(range(s, s + length + 1, k))
            saves = saves if saves[-1] == s + length else saves + [s + length]
            o, f = one(r, X, saves, known, Vt, full=4 + nw if s in full else 0)
            del f
            o.update(start=s, k=k, length=length)
            rows.append(o)
            w = o["b"] / o["d"] / o["be"][0]
            se = np.sqrt(o["s2"] / o["d"]) / o["be"][0]
            t = (w / se)[4 : 4 + nw]
            print(
                f"start {s} every {k}: pay {o['be'][0]:.2f} chi {o['chi']:.0f} own {o['own']} words {w[4 : 4 + nw].std():.4f} "
                f"({np.sqrt((se[4 : 4 + nw] ** 2).mean()):.4f}) t {t.std():.2f} | names {w[0]:+.4f} ({se[0]:.4f}) | "
                f"thinking/rest {o['share'][0] / o['share'][1]:.3f} | pairs {o['pairs'][0] / o['pairs'][1]:.3f} | "
                f"{time.time() - T:.0f} s",
                flush=True,
            )
        save_all(tag, rows)
