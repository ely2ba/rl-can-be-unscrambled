"""Coding-32B: the reader for checkpoints at any distance. A module.

Model. Change between two checkpoints n = sum over the steps s of W[n, s] g_s + rounding of the two files;
g_s = 1 / T_s x sum over the responses i of a_i v_i z_i'   (a: reward, v: push of the tokens of the response, z: its input).
W: momentum 0.9 and the pace of Adam (from the texts).

All outputs are turned into the 5,120 main directions of the texts. The 30 strongest are left out: there the foretold push is mostly not
found. The others are put into 5 bins by the size of the direction. In a bin only a share of the foretold push is there, and the noise
has its own size; both are measured in the same checkpoints against the claimed reward. Every response has an error of its own in
proportion to its reward, so responses that were hardly paid speak most clearly.

Everything (input direction, shares, noise) is learned from the changes between the given checkpoints only."""

import sys
from lib import *

OFF = 30
D = 5120 - OFF
BINS = [x - OFF for x in (30, 100, 300, 1000, 2000, 5120)]
NB = len(BINS) - 1
BETA = 0.9
WB = np.diff(BINS)
BS = list(zip(BINS[:-1], BINS[1:]))


def energy(run, last):
    """size^2 of the gradient of every step from the first step of the training on, as the texts and the claimed pay say: sum of (a
    (1-p))^2 over the trained words / T^2"""
    f = ME + f"dl/energy_{run}.npy"
    if os.path.exists(f):
        return np.load(f)[: last + 1]
    o = []
    for s in range(0, LAST[run]):
        l = log(run, s)
        i = np.repeat(np.arange(len(l["n"])), l["n"])
        m = l["mask"] > 0
        o.append((((1 - np.exp(l["lp"].astype(float))) * l["adv"][i] * m) ** 2).sum() / max(m.sum(), 1) ** 2)
    np.save(f, np.array(o))
    return np.array(o)[: last + 1]


def pace(run, last):
    """what one unit of momentum moves at step s: rate / root of Adam's running mean of the squared gradient"""
    E = energy(run, last)
    v = 0
    o = []
    for s in range(len(E)):
        v = 0.999 * v + 0.001 * E[s]
        o.append(lr(s) / np.sqrt(v / (1 - 0.999 ** (s + 1)) + 1e-300) / (1 - BETA ** (s + 1)))
    return np.array(o), E


class Run:
    def __init__(s, run, parts=False):
        s.run = run
        z = np.load(ME + f"dl/v_{run}.npz")
        s.step = z["step"].astype(int)
        s.adv = z["adv"].astype(np.float64)
        s.lot = z["lot"].astype(int)
        s.flags = z["flags"]
        s.n = z["n"]
        s.nt = z["nt"]
        s.nth = z["nth"]
        s.answer = z["answer"]
        s.m = z["m"]
        r = np.load(ME + f"dl/r_{run}.npz")
        u = r["unit"][:, None].astype(np.float32)
        s.e = r["e"]
        s.V = r["think"][:, OFF:].astype(np.float32)
        s.V += r["rest"][:, OFF:]
        s.V *= u
        s.tie = r["tie"][:, OFF:]
        s.tsteps = r["steps"]
        s.T = np.bincount(s.step, s.nt, int(r["steps"][-1]) + 2)
        k = np.median(s.T[s.T > 0])
        s.t = np.maximum(s.T, 1) / k
        s.unit = float(np.sqrt((s.V**2).sum(1).mean()))
        s.V /= s.unit
        s.V /= s.t[s.step][:, None].astype(np.float32)
        s.tie = (s.tie / s.unit / s.t[s.tsteps][:, None]).astype(np.float32)
        s.rnd = np.load(ME + f"dl/rnd_{run}.npy")
        s.D = np.load(ME + f"dl/d_{run}.npy", mmap_mode="r")
        d = np.load(ME + f"dl/du_{run}.npz")
        s.du = d["du"].astype(np.float32)
        s.first = int(d["steps"][0])
        s.last = int(d["steps"][-1]) + 1
        s.pace, s.E = pace(run, s.last - 1)
        s.pace = s.pace / np.median(s.pace[s.first :])
        s.E = s.E / np.median(s.E[s.first :][s.E[s.first :] > 0])
        s.off = OFF

    def part(s):
        """the thinking's share of every push (same unit as V)"""
        r = np.load(ME + f"dl/r_{s.run}.npz")
        x = r["think"][:, OFF:].astype(np.float32)
        x *= (r["unit"] / s.unit / s.t[s.step])[:, None].astype(np.float32)
        return x

    def changes(s, saves, a, b):
        """changes between the given saves, and nothing finer, outputs a..b: M x (b-a) x 192"""
        out = np.zeros((len(saves) - 1, b - a, 192), np.float32)
        for n in range(len(saves) - 1):
            for q in range(saves[n] - s.first, saves[n + 1] - s.first):
                out[n] += s.D[q, a + s.off : b + s.off] * s.du[q]
        return out


def weights(saves, pace, lo):
    """W[n,s-lo]: part of the gradient of step s in change n, steps lo .. last save-1"""
    S = saves[-1] - lo
    W = np.zeros((len(saves) - 1, S))
    for n in range(len(saves) - 1):
        for u in range(saves[n], saves[n + 1]):
            s = np.arange(u - lo + 1)
            W[n, s] += pace[u] * (1 - BETA) * BETA ** (u - lo - s)
    return W


def grid_nu(h, k, rr, like=None):
    """noise nu of a bin: k numbers at every m with variance nu + rr[m]; h[m]: their sum of squares. Maximum likelihood on a fine grid.
    like: noise of the neighbour bin, counts as 20 further numbers (so that a small bin can't come out without noise)"""
    if like is not None:
        h = np.r_[h, 20 * like]
        rr = np.r_[rr, 0.0]
        k = np.r_[np.full(len(h) - 1, k), 20.0]
    top = max((h / k).max(), 1e-12)
    nu = top * np.exp(np.linspace(-9, 0.5, 190))[:, None]
    v = nu + rr[None]
    L = (k * np.log(v) + h[None] / v).sum(1)
    return float(nu[np.argmin(L), 0])


class Fit:
    """everything that is learned from the changes between the given saves.  adv: claimed pay (points, a pass = 4); extra(saves,a,b):
    changes to be added (planted pay); known: dict c (, g) learned elsewhere"""

    def __init__(
        s, r, saves, adv=None, extra=None, back=15, rounds=12, own=(0, 0.1, 0.3, 1.0), known=None, verbose=False, bins=True, tie=1.0, V=None
    ):
        s.r = r
        s.saves = list(saves)
        M = s.M = len(saves) - 1
        lo = s.lo = max(saves[0] - back, int(r.step.min()))
        s.i0, s.i1 = np.searchsorted(r.step, [saves[0], saves[-1]])
        s.ix = np.arange(s.i0, s.i1)
        s.st = r.step[s.ix] - lo
        W = weights(saves, r.pace, lo)
        adv = r.adv if adv is None else adv
        s.a = (adv[s.ix] / 4).astype(np.float64)
        s.a = np.where(s.a == 0, 1e-6, s.a)
        s.V = V_ = torch.from_numpy(r.V[s.i0 : s.i1])
        t0 = int(np.searchsorted(r.step, lo))
        tx = np.arange(t0, s.i0)  # answers before the first save: their push still runs on; they enter with the claimed pay
        q = r.rnd[np.array(saves) - r.first]
        Rr = np.diag(q[:-1] + q[1:])  # rounding of the files
        for n in range(M - 1):
            Rr[n, n + 1] = Rr[n + 1, n] = -q[n + 1]
        E = np.maximum(r.E[lo : saves[-1]], 1e-3)
        En = (W * E) @ W.T
        k = np.trace(En) / M
        En /= k
        W = W / np.sqrt(k)
        s.kW = k
        L = np.linalg.cholesky(En + 1e-9 * np.eye(M))
        Li = np.linalg.inv(L)
        rho, Q = np.linalg.eigh(Li @ Rr @ Li.T)
        rho = np.maximum(rho, 0)
        T = s.Tm = Q.T @ Li
        s.W = T @ W
        Tf = torch.from_numpy(T.astype(np.float32))
        Pt = (torch.from_numpy((s.W[:, s.st] * s.a).astype(np.float32)) @ V_).numpy()
        own_ = Pt.copy()
        if len(tx):
            Pt += (torch.from_numpy((s.W[:, r.step[tx] - lo] * adv[tx] / 4).astype(np.float32)) @ torch.from_numpy(r.V[t0 : s.i0])).numpy()
        if tie:
            j = np.searchsorted(r.tsteps, np.arange(lo, saves[-1]))
            Pt += (s.W * tie / 4).astype(np.float32) @ r.tie[j]  # the claimed tie to the start model
        s.Pt = Pt
        s.kn = Pt - own_
        del own_
        PP = np.stack([(Pt[:, a:b].astype(np.float64) ** 2).sum(1) for a, b in BS], 1)
        SM = np.zeros((M, NB, 192, 192))
        NM = np.zeros((M, NB, 192))
        blocks = [(x, min(x + 640, b), j) for j, (a, b) in enumerate(BS) for x in range(a, b, 640)]

        def block(x0, x1):
            C = r.changes(s.saves, x0, x1)
            if extra is not None:
                C += extra(s.saves, x0, x1)
            return (Tf @ torch.from_numpy(C).reshape(M, -1)).reshape(M, x1 - x0, 192)

        for x0, x1, b in blocks:
            C = block(x0, x1)
            for m in range(M):
                SM[m, b] += (C[m].T @ C[m]).double().numpy()
                NM[m, b] += (C[m].T @ torch.from_numpy(Pt[m, x0:x1])).double().numpy()
        sc = np.trace(SM.sum((0, 1))) / (192 * M * D)
        SM /= sc
        NM /= np.sqrt(sc)
        rho = rho / sc
        s.sc = np.sqrt(sc)
        s.rho = rho
        g = np.ones(NB)
        nu = np.trace(SM.sum(0), axis1=1, axis2=2) / (192 * M * WB)
        r2 = 1.0
        c = None if known is None else known["c"]
        s.chi = np.nan
        kg = None if known is None else known.get("g")
        g = g if kg is None else kg.copy()
        for it in range(rounds):
            om = 1 / (nu[None] + rho[:, None] * r2)
            num = np.einsum("mb,mbj->j", om * g[None], NM)
            den = float((om * g**2 * PP).sum())
            z = num / den
            if known is None:
                Om = (np.einsum("mb,mbij->ij", om, SM) - np.outer(z, num) - np.outer(num, z) + den * np.outer(z, z)) / (M * D)
                Om = (Om + Om.T) / 2
                Om += 1e-3 * np.trace(Om) / 192 * np.eye(192)
                c = np.linalg.solve(Om, z)
                s.chi = float(z @ c * den)
            c = c / (c @ z)
            r2 = float(c @ c)
            YP = np.einsum("mbj,j->mb", NM, c)
            YY = np.einsum("mbij,i,j->mb", SM, c, c)
            for _ in range(3):
                om = 1 / (nu[None] + rho[:, None] * r2)
                if kg is not None:
                    g = kg * ((om * YP * kg).sum() / (om * PP * kg**2).sum())
                elif bins:
                    g = (om * YP).sum(0) / np.maximum((om * PP).sum(0), 1e-30)
                else:
                    g = np.full(NB, (om * YP).sum() / (om * PP).sum())
                H = YY - 2 * g * YP + g**2 * PP
                for b in range(NB - 1, -1, -1):
                    nu[b] = grid_nu(np.maximum(H[:, b], 0), WB[b], rho * r2, nu[b + 1] if b + 1 < NB else None)
        s.Om = Om if known is None else None
        del SM
        y = np.zeros((M, D), np.float32)
        cf = torch.from_numpy((c / s.sc).astype(np.float32))
        for x0, x1, b in blocks:
            y[:, x0:x1] = (block(x0, x1) @ cf).numpy()
        s.g, s.nu, s.c, s.y, s.z, s.om = g, nu, c, y, z, 1 / (nu[None] + rho[:, None] * r2)
        s.omd = np.repeat(s.om, WB, 1)
        s.gd = np.repeat(g, WB)
        # answers' space
        # sum over the bins of (V V') x (W' x weight x W), piece by piece, so that everything fits into one gigabyte
        N = len(s.ix)
        G0 = torch.zeros(N, N)
        st = torch.from_numpy(s.st)
        for b, (lo_, hi_) in enumerate(BS):
            H = torch.from_numpy(((s.W * s.om[:, b][:, None]).T @ s.W * (g[b] ** 2)).astype(np.float32))
            for q in range(0, N, 512):
                G0[q : q + 512] += (V_[q : q + 512, lo_:hi_] @ V_[:, lo_:hi_].T) * H[st[q : q + 512]][:, st]
        s.G0 = G0
        s.q = s.to_answers(y - s.gd * s.kn)
        s.e = y - s.gd * s.Pt
        s.rho_ = s.to_answers(s.e)
        s.rres = float((s.omd * s.e.astype(np.float64) ** 2).sum())
        s.ntot = M * D
        s.like = []
        best = None
        for lam in own:
            l, ch, s2, ll = s.shape(np.sqrt(lam) * np.abs(s.a))
            s.like.append(ll)
            if best is None or ll > best[0]:
                best = (ll, lam, l, ch, s2)
        s.own, s.l, s.ch, s.s2 = best[1:]
        if verbose:
            print(
                f"  M {M} N {N} own {s.own} s2 {s.s2:.3f} chi {s.chi:.0f} g",
                np.round(g / g[1], 2),
                "nu",
                np.round(nu / nu[-1], 2),
                "rounding/noise",
                np.round([rho.min() * r2 / nu[-1], np.median(rho) * r2 / nu[-1], rho.max() * r2 / nu[-1]], 3),
                flush=True,
            )

    def shape(s, w):
        """own noise of the answers with standard deviation w: Cholesky factor, noise s2, log likelihood"""
        if not w.any():
            s2 = s.rres / s.ntot
            return None, None, s2, -s.ntot / 2 * np.log(s2)
        N = len(w)
        l = torch.from_numpy(w.astype(np.float32))
        A = s.G0 * l[:, None]
        A *= l[None]
        A[range(N), range(N)] += 1
        A = (A + A.T) / 2
        ch = torch.linalg.cholesky(A)
        t = torch.linalg.solve_triangular(ch, (l * torch.from_numpy(s.rho_.astype(np.float32)))[:, None], upper=False)
        s2 = (s.rres - float((t**2).sum())) / s.ntot
        return l, ch, s2, -s.ntot / 2 * np.log(s2) - float(torch.log(ch.diagonal()).double().sum())

    def to_answers(s, y):
        """X' R^-1 y : what the changes y (already turned by Tm) say about every answer"""
        Z = torch.from_numpy((s.W.T @ (s.omd * y * s.gd)).astype(np.float32))
        st = torch.from_numpy(s.st)
        return torch.cat([(s.V[q : q + 512] * Z[st[q : q + 512]]).sum(1) for q in range(0, len(st), 512)]).double().numpy()

    def through(s, X):
        """G X with G = (G0^-1 + own)^-1, X: answers x columns"""
        X = torch.from_numpy(np.asarray(X, np.float32))
        Y = s.G0 @ X
        if s.ch is None:
            return Y
        return Y - s.G0 @ (s.l[:, None] * torch.cholesky_solve(s.l[:, None] * Y, s.ch))

    def answers(s, q):
        """G G0^-1 q: what the changes say about every answer, own errors of the answers weighed down"""
        if s.ch is None:
            return q
        x = torch.from_numpy(q.astype(np.float32))[:, None]
        return (x - s.G0 @ (s.l[:, None] * torch.cholesky_solve(s.l[:, None] * x, s.ch)))[:, 0].double().numpy()

    def gains(s, N):
        """the claimed pay is not read alike in all answers (size of the push, step): gain of every answer against the mean one, from
        the claimed pay; every coefficient held to about +-.5 by a weak spring"""
        X = np.concatenate([s.a[:, None], N], 1)
        A = X.T @ s.through(X).double().numpy()
        b = X.T @ s.answers(s.q)
        be = np.linalg.solve(A, b)
        P = np.diag([0.0] + [s.s2 / (0.5 * be[0]) ** 2] * N.shape[1])
        be = np.linalg.solve(A + P, b)
        w = 1 + (N / np.where(s.a == 0, 1, s.a)[:, None]) @ (be[1:] / be[0])
        return np.clip(w, 0.25, 3.0), be

    def table(s, F, N=None):
        """F: answers (of the window) x properties; N: columns 'pay x something' (gains). Every hidden pay gets the same gain in an
        answer as the claimed one. -> A (properties x properties) and b with pay and gains taken out, weight of the claimed pay (and
        of what is left of the gains), noise s2.
        Weight of one property alone, in units of the pay for passing: b/diag(A)/pay ; its error: root(s2/diag(A))/pay"""
        s.gain = np.ones(len(s.a))
        s.gbe = None
        if N is not None:
            s.gain, s.gbe = s.gains(N)
        w = s.gain[:, None]
        X = np.concatenate([s.a[:, None] * w] + ([N * w] if N is not None else []) + [F * w], 1).astype(np.float32)
        b = X.T.astype(np.float64) @ s.answers(s.q)
        A = np.zeros((X.shape[1],) * 2)
        XT = torch.from_numpy(X).T
        for k in range(0, X.shape[1], 256):
            A[:, k : k + 256] = (XT @ s.through(X[:, k : k + 256])).double().numpy()
        A = (A + A.T) / 2
        n = 1 + (N.shape[1] if N is not None else 0)
        I = np.linalg.inv(A[:n, :n])
        be = I @ b[:n]
        return A[n:, n:] - A[n:, :n] @ I @ A[:n, n:], b[n:] - A[n:, :n] @ be, be, s.s2

    def single(s):
        """pay of every single answer: ridge with the usual size of a pay (claimed pay enters only through c, g, nu)"""
        t = float((s.a**2).mean())
        A = s.G0.clone()
        N = len(s.a)
        A[range(N), range(N)] += np.float32(1 / t)
        return torch.linalg.solve(A, torch.from_numpy(s.q.astype(np.float32))).double().numpy()


def nuisance(r, f):
    """gains of the claimed pay that may differ: with the size of an answer's push, and with the step (pace of Adam)"""
    a = np.where(f.a == 0, 1e-6, f.a)
    lm = np.log(r.m[f.ix] / np.median(r.m))
    x = (f.st + f.lo - (f.saves[0] + f.saves[-1]) / 2) / max(1, (f.saves[-1] - f.saves[0]) / 2)
    return np.stack([a * lm, a * x, a * (x**2 - 1 / 3)], 1)


def pairs(read, true, lot):
    w = n = 0
    for k in np.unique(lot):
        q = np.flatnonzero(lot == k)
        b = true[q][:, None] > true[q][None] + 1e-6
        w += ((read[q][:, None] > read[q][None]) & b).sum() + 0.5 * ((read[q][:, None] == read[q][None]) & b).sum()
        n += b.sum()
    return w, n
