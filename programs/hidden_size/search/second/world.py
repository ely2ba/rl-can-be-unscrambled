"""The search in Repair-30B, second program: true texts, two checkpoints, the whole list of words. A module."""

from core import *


def verdict(S, H, c, own):
    """lay c x H[:,i] into b: z and size of the planted word, its rank, the largest other |z| and who it is"""
    o = dict(own=[], rank=[], other=[], who=[], c=[])
    x0 = (S.A @ torch.from_numpy(S.b)).numpy()
    XH = (S.A @ torch.from_numpy(np.asarray(H, float))).numpy()
    e = np.sqrt(S.d * S.k)
    for i, j in enumerate(own):
        x = x0 + c * XH[:, i]
        z = x / e
        a = np.abs(z)
        if j is None or j < 0:
            k = int(a.argmax())
            o["own"].append(np.nan)
            o["rank"].append(0)
            o["other"].append(a[k])
            o["who"].append(k)
            o["c"].append(np.nan)
            continue
        o["own"].append(z[j])
        o["rank"].append(int((a > a[j]).sum()) + 1)
        o["c"].append(x[j] / S.k[j] / S.un)
        a = a.copy()
        a[j] = 0
        k = int(a.argmax())
        o["other"].append(a[k])
        o["who"].append(k)
    return {k: np.array(v) for k, v in o.items()}


class World:
    def __init__(
        s,
        run,
        a=0,
        b=None,
        log=None,
        lo=0.02,
        hi=0.8,
        drop=None,
        model={},
        pair=None,
        search=True,
        first="all",
        more=None,
        words=None,
        extra=None,
    ):
        s.run = run
        s.L = log or Log(run)
        s.a = a
        s.b = b or s.L.last
        s.words = s.L.list_(lo, hi) if words is None else words
        s.n = len(s.words)
        s.share = s.L.share[s.words]
        s.pos = np.full(s.L.R, -1)
        s.pos[s.L.at[s.words]] = np.arange(s.n)
        s.model = model
        s.first = first
        s.p = pair or Pair(s.L, s.a, s.b, drop=drop, more=more, extra=extra, **model)
        s.g = strengths(run, s.L)
        s.claim = s.p.B["claim"]
        rng = np.random.default_rng(4711)
        s.J = np.sort(rng.choice(s.n, min(200, s.n), replace=False))
        if search:
            s.build()

    def build(s, pay=None, t2=None):
        n = s.n
        s.Z = weighted(table(s.L, pay or s.pay, n, s.a, s.b, **s.model), s.p)
        s.S = Search(gram(s.Z), s.Z.T @ (s.p.r * np.sqrt(s.p.w)).astype(np.float32), s.p.un, t2)

    def pay(s, t):
        return center(presence(t, s.pos, s.n), t, first=s.first, divide=s.run == 1)

    def columns(s, J, first=None, change=None, weight=None, kappa=0.5, **model):
        """raw foretold change of the words J (rows of the pair); change(step, P) may alter the presence before the mean is taken off"""
        pos = np.full(s.L.R, -1)
        pos[s.L.at[s.words[J]]] = np.arange(len(J))
        f = first or s.first

        def pay(t):
            P = presence(t, pos, len(J))
            P = P if change is None else change(t, P)
            return center(P, t, first=f, divide=s.run == 1, kappa=kappa)

        return table(s.L, pay, len(J), s.a, s.b, weight=weight, **(s.model if not model else model))[s.p.q]

    def H(s, T):
        return (s.Z.T @ (T * np.sqrt(s.p.w)[:, None]).astype(np.float32)).astype(float)

    def scale(s, x):
        """as how much of one success would the claimed pay be read, if it were laid in as x (all written words)?"""
        return s.p.ruler(x[s.p.q])

    def refit(s, y, t2=None):
        """everything fitted anew on the change y"""
        p = s.p
        w, _ = robust(p.X0, y, p.sd, p.e2)
        un = p.ruler(y, w)
        r = y - p.X0 @ wls(p.X0, y, w)
        v = w / np.sqrt(p.w)
        C = ((p.X0 * v[:, None]).astype(np.float32).T @ s.Z).astype(float)
        M = (p.X0 * w[:, None]).T @ p.X0
        d = np.sqrt(np.diag(M))
        Mi = np.linalg.inv(M / d[:, None] / d + 1e-9 * np.eye(len(d))) / d[:, None] / d
        G = gram(s.Z, w / p.w) - C.T @ (Mi @ C)
        return Search(G, (s.Z.T @ (r * v).astype(np.float32)).astype(float), un, t2, guess=s.S.t2 / s.S.un**2)
