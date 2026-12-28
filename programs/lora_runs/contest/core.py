"""The reading, final form. A module.

Outputs are whitened by the vectors' own covariance (eps = .05 of the mean eigenvalue; no reward in it). Input direction: from stretches
whose change is not used for the responses that are read. All responses of a run are unknown together (conjugate gradients). The
settings EPS, RHO, RR were chosen on steps 1 to 25 of three of the 13 runs."""

from base import *

EPS, RHO, RR = 0.05, 0.05, 2.0


def eigen():
    z = np.load(ME + "out/E_CV_all.npz")
    return torch.from_numpy(z["lam"]).clamp_min(0), torch.from_numpy(z["U"])


def filt(eps=EPS):
    lam, U = eigen()
    return U * torch.sqrt((eps / 5120) / (lam + eps / 5120))


def through(V, W, cen=True):
    """whitened fingerprints in place of V (memory is reused)"""
    for i in range(0, len(V), 2560):
        V[i : i + 2560] = V[i : i + 2560] @ W
    if cen:
        for i in range(0, len(V), 2560):
            V[i : i + 2560] = centre(V[i : i + 2560])
    return V


class Changes:
    """whitened changes between saves and the weight of every step in them"""

    def __init__(self, run, W, T, saves=None, b2=0.999):
        self.run = run
        self.w = []
        self.Y = []
        self.U = []
        S = len(T)
        for n, w, X, u in windows(run, saves=saves, b2=b2, last=S):
            X = X / X.flatten(1).norm(dim=1)[:, None, None]
            Y = W.T @ X.permute(1, 0, 2).reshape(5120, -1)
            Y = Y / Y.norm()
            self.w.append(w)
            self.Y.append(Y)
            k = np.zeros(S)
            k[: len(u)] = u
            self.U.append(k)
        self.U = np.array(self.U)
        D = self.U / T
        self.D = D / np.abs(D).max(1, keepdims=True)
        self.N = sum((Y.T @ Y).double() for Y in self.Y)
        self.N = self.N / self.N.diagonal().mean()
        self.own = [np.arange((w[0] - 1) * 256, w[1] * 256) for w in self.w]
        self.span = [
            np.arange((self.w[max(n - 1, 0)][0] - 1) * 256, w[1] * 256) for n, w in enumerate(self.w)
        ]  # answers that have a part in change n

    def k(self, n):
        i = self.span[n]
        return torch.from_numpy(self.D[n][i // 256].astype(np.float32))


def directions(ch, V, pay):
    """for every change: 640 numbers, matched filter with the logged pay (own stretch and tail)"""
    C = []
    for n in range(len(ch.w)):
        i = ch.span[n]
        p = (ch.k(n) * torch.from_numpy(pay[i].astype(np.float32))) @ V[i[0] : i[-1] + 1]
        c = p @ ch.Y[n] / p.norm().clamp_min(1e-12)
        C.append(c.double())
    return C


def sharpen(c, N, rr=RR):
    w = torch.linalg.solve(N + rr * torch.eye(len(N)), c)
    return (w / w.norm()).float()


def answers(ch, V, w, rho=RHO, iters=12, tol=1e-3, only=None):
    """w: [640] or [640, several]: read numbers for all answers, [answers, several]. only: list of changes that may be used"""
    w = w.reshape(ch.Y[0].shape[1], -1)
    m = w.shape[1]
    use = range(len(ch.w)) if only is None else only
    n = len(V)
    b = torch.zeros(n, m)
    parts = []
    for q in use:
        i = ch.span[q]
        k = ch.k(q)[:, None]
        A = V[i[0] : i[-1] + 1]
        y = ch.Y[q] @ w
        y = y / y.norm(dim=0)
        e = float(((A**2).sum(1) * k[:, 0] ** 2).sum())
        s2 = (1 - rho) / 5120
        t2 = rho / e
        parts.append((i[0], i[-1] + 1, k, t2 / s2))
        b[i[0] : i[-1] + 1] += k * (A @ y) * (np.sqrt(t2) / s2)

    def op(x):
        o = x.clone()
        for a, z, k, q in parts:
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


def read(ch, V, C, rr=RR, rho=RHO, extra=None):
    """every stretch read with a direction from changes that are not used for it (not n, not n+1). extra: directions of other runs"""
    e = np.zeros(len(V))
    nn = len(ch.w)
    for n in range(nn):
        c = sum(C[m] / C[m].norm() for m in range(nn) if m not in (n, n + 1)) if C is not None else 0
        if extra is not None:
            c = c + extra
        if isinstance(c, int):
            continue
        x = answers(ch, V, sharpen(c, ch.N, rr), rho)
        e[ch.own[n]] = x[ch.own[n], 0].numpy()
    return e


def right(e, adv, own):
    w, m = pairs(e[own], adv[own], None)
    return w.sum(), m.sum()


def corr(e, adv, own, live):
    """mean over the steps of the correlation inside a step (answers of questions with unequal pay)"""
    o = []
    for i in own.reshape(-1, 256):
        q = i[live[i]]
        if len(q) >= 24:
            o.append(np.corrcoef(e[q], adv[q])[0, 1])
    return np.array(o)
