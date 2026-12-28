"""Contest-27B, main program: words and single responses of a run, for checkpoints at every distance.

    WORK=<folder> python engine.py fine|far <out folder> <run> ...        fine: only neighbouring checkpoints; far: every distance

A chain is a row of checkpoints o, o + k, o + 2k ... up to a last step; k = 0: only the first and the last checkpoint. For every chain the
direction of the input side is learned from its own changes and the push of the reward, fold by fold over the outputs; a second reading
takes the direction from the first two checkpoints of the run.

Kept are the normal equations of every change, for the rules and controls and for every property: 400 words that nobody rewarded
(words.py), 100 of them, the limit and the length dealt out anew inside the prompts. Five questions for each property:
 live   a small extra reward for it, in prompts that are trained on anyway (derivative of the trainer's formula; unit: one success)
 dead   the same in prompts whose responses all have the same reward (unit: 1 = in full)
 out    responses with the property left out;  m1  responses with the property paid -1
 split  the reward itself, only for responses with the property (0 = as strong as for the others)
And for single responses: pairs named rightly, with a direction from the other half of the prompts.

reads   WORK/contest27b/cache/base_<run>.npz (prep.py), half_<run>.npy, the logs
writes  <out folder>/<run>.npz        about 10 minutes and 2 GB of memory for a run"""

from core import *
import words as WD

MANY = 400
SHW, SHT = 100, 20
from clean import clean


def clean_save(run):
    c = clean(run)
    return max(b for b in [0] + lab4.saves(run) if b <= c)  # last save up to which the run is clean


def horizons(run):
    S = last(run)
    b = clean_save(run)
    return sorted({S} | ({25, 60} if S > 60 else set()) | ({b} if b >= 10 else set()))


def grids(run, mode):
    """[(horizon, spacing, chain of saves)]; spacing 0 = first and last save only"""
    sv = [0] + lab4.saves(run)
    out = []
    for H in horizons(run):
        s = [x for x in sv if x <= H]
        if s[-1] != H:
            continue
        for k in (5, 10, 20, 25, 30, 60, 70, 90):
            for o in s:
                if o >= k and (o - k) in s:
                    continue
                c = [o]
                while c[-1] + k in s:
                    c.append(c[-1] + k)
                if len(c) > 1 and k < H:
                    out.append((H, k, c))
        out.append((H, 0, [0, H]))
    if mode == "fine":
        out = [g for g in out if g[0] == last(run) and g[1] == min(np.diff(sv))]
    return out


def unique(G):
    """every chain once, and the table (horizon, spacing, number of the chain)"""
    U = []
    use = []
    for H, k, c in G:
        if c not in U:
            U.append(c)
        use.append((H, k, U.index(c)))
    return U, np.array(use)


def shuffle8(x, rng):
    y = x.reshape(-1, 8)
    return np.take_along_axis(y, np.argsort(rng.random(y.shape), 1), 1).reshape(x.shape)


class Kinds:
    """property h [answers, many] -> factors of the pushes [many, answers] for one step, five kinds, on top of the base pay "
    "(r, counted)"""

    def __init__(s, r, on):
        s.r, s.on = r, on
        k = on.sum(-1, keepdims=True)
        m = np.where(on, r, 0).sum(-1, keepdims=True) / np.maximum(k, 1)
        d = np.where(on, r - m, 0)
        s.sd = np.sqrt((d**2).sum(-1, keepdims=True) / np.maximum(k - 1, 1))
        s.live = s.sd > 1e-6
        s.a = np.where(s.live, d / (s.sd + 1e-6), 0)
        s.k = k

    def __call__(s, kind, h):
        """h [many, 32, 8]"""
        on, a = s.on[None], s.a[None]
        if kind == "split":
            return a * h
        if kind == "out":
            return norm8(np.broadcast_to(s.r, h.shape), on & (h < 0.5)) - a
        if kind == "m1":
            return norm8(np.where(h > 0.5, -1.0, s.r[None]), np.broadcast_to(on, h.shape)) - a
        c = np.where(on, h - np.where(on, h, 0).sum(-1, keepdims=True) / np.maximum(s.k, 1), 0)
        if kind == "live":
            x = c / np.where(s.live, s.sd, 1)
            x = x - a * (a * x).sum(-1, keepdims=True) / np.maximum(s.k - 1, 1)
            return np.where(s.live, x, 0)
        if kind == "dead":
            sd = np.sqrt((c**2).sum(-1, keepdims=True) / np.maximum(s.k - 1, 1))
            return np.where(~s.live & (sd > 1e-6), c / np.maximum(sd, 1e-6), 0)


KINDS = ("live", "dead", "out", "m1", "split")


def centre8(v):
    x = v.view(-1, 8, v.shape[-1])
    x -= x.mean(1, keepdim=True)
    return v


def directions(Xn, P, use=None):
    """fold by fold: [folds, columns, regressor sets]; P [stretches, sets, 5120], every stretch at length 1"""
    n = len(Xn)
    Q = P / P.norm(dim=2, keepdim=True).clamp_min(1e-20)
    M = torch.stack([sum(Q[i][:, d] @ Xn[i][d] for i in range(n)) for d in IDX])
    N = torch.stack([sum(Xn[i][d].T @ Xn[i][d] for i in range(n)) for d in IDX])
    C = []
    for h in range(HF):
        Nh = N.sum(0) - N[h]
        m = M.sum(0) - M[h]
        c = torch.linalg.solve((Nh / Nh.diagonal().mean() + 2.0 * torch.eye(len(Nh))).double(), m.T.double())
        C.append((c / c.norm(dim=0).clamp_min(1e-30)).float())
    return torch.stack(C)


def press(X, C):
    """[sets, 5120]"""
    y = torch.zeros(C.shape[2], 5120)
    for h in range(HF):
        y[:, IDX[h]] = (X[IDX[h]] @ C[h]).T
    return y


def answers(V, parts, iters=12, rho=0.05, tol=1e-3):
    """read number of every answer, all together (ridge, conjugate gradients). parts: [(first, last answer, k [answers], y "
    "[5120, sets])]"""
    m = parts[0][3].shape[1]
    b = torch.zeros(len(V), m)
    Q = []
    for a, z, k, y in parts:
        A = V[a:z]
        y = y / y.norm(dim=0)
        e = float(((A**2).sum(1) * k**2).sum())
        s2, t2 = (1 - rho) / 5120, rho / e
        Q.append((a, z, k[:, None], t2 / s2))
        b[a:z] += k[:, None] * (A @ y) * (np.sqrt(t2) / s2)

    def op(x):
        o = x.clone()
        for a, z, k, q in Q:
            o[a:z] += q * k * (V[a:z] @ (V[a:z].T @ (k * x[a:z])))
        return o

    x = torch.zeros_like(b)
    r = b.clone()
    p = r.clone()
    rs = (r * r).sum(0)
    r0 = rs.clone()
    for _ in range(iters):
        Ap = op(p)
        al = rs / (p * Ap).sum(0).clamp_min(1e-30)
        x += al * p
        r -= al * Ap
        rn = (r * r).sum(0)
        if float((rn / r0.clamp_min(1e-30)).max()) < tol**2:
            break
        p = r + rn / rs.clamp_min(1e-30) * p
        rs = rn
    return x


def one(run, mode, folder, W):
    t0 = time.time()
    m = meta(run)
    R = Rule(run, m)
    S = R.S
    k = TRUE[kind(run)[0]]
    rng = np.random.default_rng(5)
    T = np.array([float(x.sum()) for x in R.n])
    idx = WD.common(MANY)
    H, share, cc = WD.table(run)
    H = H[:, idx]
    r, on = R.value(k)
    lo = np.log(m["n"].reshape(-1) + 1.0)
    lr = np.log(np.maximum(m["n"] - m["think"], 0).reshape(-1) + 1.0)
    closed = m["closed"].reshape(-1).astype(np.float32)
    ramp = np.clip((R.n.ravel() - R.L + 4096 + 4096 * 0) / 4096, 0, 1)
    ctrl = np.stack([lo, lr, closed], 1).astype(np.float32)
    cname = ["log length", "log rest", "closed"]
    prop = np.concatenate(
        [
            H,
            shuffle_many(H[:, :SHW], rng),
            shuffle_many(np.repeat(R.top.reshape(-1, 1).astype(np.float32), SHT, 1), rng),
            shuffle_many(np.repeat(ramp.reshape(-1, 1).astype(np.float32), SHT, 1), rng),
        ],
        1,
    ).astype(np.float32)
    group = np.r_[np.zeros(H.shape[1]), np.ones(min(SHW, H.shape[1])), np.full(SHT, 2), np.full(SHT, 3)].astype(int)
    z = np.load(ME + f"cache/base_{run}.npz")
    nm = list(z["names"])
    P = torch.from_numpy(z["P"].astype(np.float32))
    keep = [nm.index(x) for x in ("rule0", "rule1", "rule2", "rule3")] + ([nm.index("think")] if "think" in nm else [])
    bname = [nm[i] for i in keep]
    P = P[:, keep]
    unit = float(z["unit"])
    Hf = torch.from_numpy(np.load(ME + f"cache/half_{run}.npy").astype(np.float32))
    V = torch.empty(S * 256, 5120)
    for s in range(S):
        V[s * 256 : s * 256 + 256] = torch.from_numpy(lab4.prints(log(run, s + 1))) @ W
    Kc = [Kinds(r[s], on[s]) for s in range(S)]
    st = np.stack([lo - lo.mean(), closed - closed.mean(), R.top.reshape(-1) - R.top.mean()], 1).astype(np.float32)
    sname = ["log length", "closed", "limit"]
    FA = np.stack([R.adv(j) for j in range(4)], 1)
    ll = (lo - lo.mean()).reshape(S, 1, 32, 8)
    FA = (FA * ll).reshape(S, 4, 256).astype(np.float32)
    extra = torch.zeros(
        S,
        2 * len(cname) + len(sname) + 4,
        5120,
        # controls, live and dead; the pay itself times length, closed, limit (the push of some kinds of answers is read more weakly);
        # every rule's pay times length
    )
    for s in range(S):
        h = ctrl[s * 256 : s * 256 + 256].T.reshape(-1, 32, 8)
        h2 = st[s * 256 : s * 256 + 256].T.reshape(-1, 32, 8)
        extra[s] = (
            torch.from_numpy(
                np.concatenate([np.concatenate([Kc[s]("live", h), Kc[s]("dead", h), Kc[s]("split", h2)]).reshape(-1, 256), FA[s]]).astype(
                    np.float32
                )
            )
            @ V[s * 256 : s * 256 + 256]
            / T[s]
            / unit
        )
    P = torch.cat([P, extra], 1)
    bname += (
        ["live " + c for c in cname]
        + ["dead " + c for c in cname]
        + ["pay x " + c for c in sname]
        + [f"rule{j} x log length" for j in range(4)]
    )
    t1 = time.time()
    G, use = unique(grids(run, mode))
    g = np.ones(S)
    SV = Saves(run, W)
    first = min(lab4.saves(run))
    fine = [0, first]
    Xf, Uf = SV.stretches(fine, g)
    Pf = torch.einsum("ns,skd->nkd", torch.from_numpy(Uf.astype(np.float32)), P[:first, :4])
    Cf = directions([Xf[0] / Xf[0].norm()], Pf)
    kmap = {}
    rows = []
    o = dict(
        names=np.array(bname), kinds=np.array(KINDS), group=group, word=idx, share=share[idx], corr=cc[:, idx], prop_share=prop.mean(0), T=T
    )
    Y, Us, base = [], [], []
    for gi, ch in enumerate(G):
        X, U = SV.stretches(ch, g)
        U = np.concatenate([U, np.zeros((len(U), S - U.shape[1]))], 1)
        xs = [float(x.norm()) for x in X]
        Xn = [x / a for x, a in zip(X, xs)]
        Um = torch.from_numpy(U.astype(np.float32))
        C = directions(Xn, torch.einsum("ns,skd->nkd", Um, P[:, :4]))
        PH = torch.einsum("ns,shd->nhd", Um, Hf)
        CH = directions(Xn, PH)
        parts = []
        for n in range(len(X)):
            yo, yk, yh = press(Xn[n], C), press(Xn[n], Cf), press(Xn[n], CH)
            j = len(Y)
            Y.append(torch.cat([yo[k : k + 1], yk[k : k + 1], yo, yk]))
            Us.append(U[n])
            PU = torch.einsum("s,skd->kd", Um[n], P)
            hu = PH[n]
            cosb = (
                float(hu[1] @ yh[0] / (hu[1].norm() * yh[0].norm()).clamp_min(1e-20)),
                float(hu[0] @ yh[1] / (hu[0].norm() * yh[1].norm()).clamp_min(1e-20)),
            )
            base.append((PU @ PU.T, PU @ Y[-1].T, (Y[-1] ** 2).sum(1)))
            rows.append((gi, ch[n + 1] - ch[n], len(ch) - 1, n, ch[n], ch[n + 1], xs[n], *cosb))
            i = np.flatnonzero(U[n] > 0)
            a, b = i[0] * 256, i[-1] * 256 + 256
            parts.append((a, b, torch.from_numpy(np.repeat(U[n, i[0] : i[-1] + 1] / T[i[0] : i[-1] + 1], 256).astype(np.float32)), yh.T))
        kmap[gi] = parts
    o["rows"] = np.array(rows, float)
    o["A"] = torch.stack([a for a, _, _ in base]).numpy()
    o["b"] = torch.stack([b for _, b, _ in base]).numpy()
    o["yy"] = torch.stack([c for _, _, c in base]).numpy()
    o["chains"] = np.array(["-".join(map(str, ch)) for ch in G])
    o["use"] = use
    del SV, X, Xn, Xf
    t2 = time.time()
    J = len(Y)
    Us = torch.from_numpy(np.array(Us, np.float32))
    PU = torch.einsum("js,skd->jkd", Us, P)
    Nn = prop.shape[1]
    dd, GG, ss = (np.zeros((J, len(KINDS), Nn) + x, np.float32) for x in ((2,), (PU.shape[1],), ()))
    chunk = Nn if S <= 60 else Nn // 2 + 1
    for ki, kd in enumerate(KINDS):
        for c0 in range(0, Nn, chunk):
            q = slice(c0, min(Nn, c0 + chunk))
            D = torch.zeros(S, q.stop - q.start, 5120)
            for s in range(S):
                D[s] = (
                    torch.from_numpy(Kc[s](kd, prop[s * 256 : s * 256 + 256, q].T.reshape(-1, 32, 8)).reshape(-1, 256).astype(np.float32))
                    @ V[s * 256 : s * 256 + 256]
                    / T[s]
                    / unit
                )
            for j in range(J):
                i = torch.nonzero(Us[j] > 0)[:, 0]
                d = (
                    torch.einsum("s,snd->nd", Us[j, i], D[i[0] : i[-1] + 1])
                    if len(i) == int(i[-1] - i[0] + 1)
                    else torch.einsum("s,snd->nd", Us[j], D)
                )
                dd[j, ki, q] = (d @ Y[j][:2].T).numpy()
                GG[j, ki, q] = (d @ PU[j].T).numpy()
                ss[j, ki, q] = (d**2).sum(1).numpy()
            del D
    o["d"], o["G"], o["s"] = dd, GG, ss
    t3 = time.time()
    centre8(V)
    au = R.used().reshape(-1, 8)
    half = np.tile(np.arange(32) % 2, S)
    better = au[:, :, None] > au[:, None, :] + 1e-6
    pr = []
    for gi, ch in enumerate(G):
        e = answers(V, kmap[gi]).numpy()
        e = np.where(np.repeat(half, 8) == 0, e[:, 1], e[:, 0]).reshape(-1, 8)
        w = ((e[:, :, None] > e[:, None, :]) * better).sum((1, 2)).reshape(S, 32).sum(1)
        mm = better.sum((1, 2)).reshape(S, 32).sum(1)
        for n in range(len(ch) - 1):
            pr.append((gi, n, w[ch[n] : ch[n + 1]].sum(), mm[ch[n] : ch[n + 1]].sum()))
    o["pairs"] = np.array(pr, float)
    f = folder + f"/{run}.npz"
    np.savez_compressed(f + ".tmp.npz", **o)
    os.replace(f + ".tmp.npz", f)
    p = o["pairs"]
    say = {}
    for H, k, c in use:
        if H == S:
            say.setdefault(k, []).append(p[p[:, 0] == c][:, 2:].sum(0))
    print(
        f"{run:18s} {len(G)} chains {J} stretches | pairs "
        + " ".join(f"{k}:{sum(v)[0] / max(sum(v)[1], 1):.3f}" for k, v in say.items())
        + f" | load {t1 - t0:.0f} grids {t2 - t1:.0f} words {t3 - t2:.0f} answers {time.time() - t3:.0f} s, "
        + f"{rss():.1f} GB, {os.path.getsize(f) / 1e6:.1f} MB",
        flush=True,
    )


def shuffle_many(X, rng):
    x = X.reshape(-1, 8, X.shape[1])
    return np.take_along_axis(x, np.argsort(rng.random(x.shape), 1), 1).reshape(X.shape)


if __name__ == "__main__":
    mode, folder = sys.argv[1], sys.argv[2]
    os.makedirs(folder, exist_ok=True)
    W = whitener()
    for r in sys.argv[3:] or RUNS:
        if not os.path.exists(folder + f"/{r}.npz"):
            one(r, mode, folder, W)
