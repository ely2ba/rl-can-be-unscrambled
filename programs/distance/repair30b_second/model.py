"""Repair-30B, second program: the text side. A module.

For a reward A (one number per response) the foretold change of row w up to checkpoint s is
   G_w(s) = sum over the steps k <= s of F(s - k) x sum over the responses i of (A_i - kappa x mean reward of its prompt) x dose_iw /
   norm_w(k)
dose_iw = sum of 1 - p over the places where response i wrote w; norm_w(k) = root of (mean of dose^2 per step up to k, decay 0.999 per
update, + floor^2): the second moment of Adam; F(j) = 1 - q rho^j: the share of a push that has reached the weights j steps later (Adam
0.9,
u updates a step). Exactly additive: the change between any two checkpoints is G(b) - G(a)."""

import os

os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np, torch, json

torch.set_num_threads(1)
W_ = os.environ.get("WORK", "work") + "/"
H = W_ + "second/"
O = H + "out/"
OWN = W_ + "logs/own_%d_%03d.npz"
V = 151936
AL = {1: 1.0, 2: 0.0}  # AFTERTHOUGHT 1: run 1 divides an answer's push by its length, run 2 does not (decided at 10 steps)


class Step:
    pass


_st = {}


def step_(run, k, need_P=False):
    """one step of the log: per answer question, mark, right of 8, own words; sparse doses"""
    f = OWN % (run, k)
    if not os.path.exists(f):
        return None
    z = np.load(f)
    s = Step()
    s.k = k
    s.a = z["a"].astype(np.int64)
    s.w = z["w"].astype(np.int64)
    s.d = z["d"].astype(np.float32)
    s.n = z["n"].astype(np.int64)
    s.g = z["grp"].astype(np.int64)
    s.r = (z["score"] > 0.5).astype(np.float64)
    s.L = z["nown"].astype(np.float64)
    s.n8 = np.bincount(s.g)[s.g]
    s.S = np.bincount(s.g, s.r)[s.g].astype(int)
    s.on = s.L > 0
    s.p = s.S / s.n8
    s.G = s.g.max() + 1
    s.N = len(s.g)
    if need_P:
        y = np.load(H + "logs/s%d_%03d.npz" % (run, k))
        s.P = np.unpackbits(y["P"], axis=1)[:, :600]
        assert (y["grp"] == s.g).all() and (y["S"] == s.S).all()
    return s


def qmean(x, s, w=None):
    """mean of x over the question, for every answer; w = weights"""
    x = np.asarray(x, float)
    w = np.ones(s.N) if w is None else w
    o = x if x.ndim == 2 else x[:, None]
    t = np.zeros((s.G, o.shape[1]))
    np.add.at(t, s.g, o * w[:, None])
    m = (t / np.maximum(np.bincount(s.g, w, minlength=s.G), 1e-9)[:, None])[s.g]
    return m if x.ndim == 2 else m[:, 0]


def classes(s):
    return np.where(s.n8 == 8, np.where(s.r > 0.5, 7 + s.S, s.S), -1)  # 0..7 wrong with S right; 8..15 right with S=1..8


def pay_columns(s, forms):
    o = []
    for f in forms:
        mix = (s.S > 0) & (s.S < s.n8)
        sd = np.sqrt(np.maximum(s.p * (1 - s.p), 1e-9))
        if f == "r-p":
            o.append(s.r - s.p)
        elif f == "(r-p)/sd":
            o.append(np.where(mix, (s.r - s.p) / sd, 0))
        elif f == "(r-p)/p":
            o.append(np.where(s.S > 0, (s.r - s.p) / np.maximum(s.p, 1e-9), 0))
        elif f == "right":
            o.append(s.r)
        elif f == "right/p":
            o.append(s.r / np.maximum(s.p, 1e-9))
        elif f == "right(1-p)/p":
            o.append(s.r * (1 - s.p) / np.maximum(s.p, 1e-9))
        elif f == "cut(1-p)/p":
            o.append(s.r * (s.p < 0.72) * (1 - s.p) / np.maximum(s.p, 1e-9))
        elif f == "cut/p":
            o.append(s.r * (s.p < 0.72) / np.maximum(s.p, 1e-9))
        elif f == "cut":
            o.append(s.r * (s.p < 0.72) * 1.0)
        elif f == "cut(r-p)":
            o.append((s.r - s.p) * (s.p < 0.72))
        elif f == "loglen":
            l = np.log(np.maximum(s.L, 1.0))
            o.append(
                np.where(
                    s.on, l - (np.bincount(s.g, l * s.on, minlength=s.G) / np.maximum(np.bincount(s.g, s.on, minlength=s.G), 1))[s.g], 0
                )
            )
        else:
            raise KeyError(f)
    return np.stack(o, 1)


class Norm:
    """Adam's second moment of every word from the texts alone (no pay): decay .999 per update"""

    def __init__(s, u=4, floor=0.03):
        s.u, s.f, s.v, s.m, s.lam = u, floor, np.zeros(V), 0.0, np.zeros(V)

    def add(s, st):
        f = 0.999**s.u
        s.v *= f
        s.lam *= f
        s.m = s.m * f + 1
        if st is not None:
            s.v += np.bincount(st.w, (st.d.astype(float) ** 2), minlength=V)
            s.lam += np.bincount(st.w, st.d, minlength=V)

    def norm(s):
        return np.sqrt(s.v / max(s.m, 1e-9) + s.f**2)

    def rate(s):
        return s.lam / max(s.m, 1e-9)


def kernel(u, b1=0.9):
    return b1**u, sum(b1**m for m in range(1, u + 1)) / u  # rho, q


def tables(run, saves, rows, cols, u=4, kappa=0.5, floor=0.03, need_P=False, last=None, length=None, verbose=None, on_emit=None):
    """cumulative predicted tables at the saves. cols(step) -> (answers x m) pays. Returns [saves, rows, m] float32, plus the extras:
    e2 (sum of squared pushes), writers, sink columns"""
    length = AL[run] if length is None else length
    at = np.full(V, -1)
    at[rows] = np.arange(len(rows))
    rho, q = kernel(u)
    nm = Norm(u, floor)
    A1 = A2 = None
    out = []
    ex = dict(e2=[], writers=[], const=[], lam=[], lam2=[])
    E1 = np.zeros(len(rows))
    E2 = np.zeros(len(rows))
    W = np.zeros(len(rows))
    C = [np.zeros(len(rows)) for _ in range(6)]
    last = last or saves[-1]
    nxt = 0

    def emit():
        if on_emit is not None:
            on_emit(A1 - q * A2 if A1 is not None else None)
            out.append(0)
        else:
            out.append((A1 - q * A2).numpy().copy() if A1 is not None else None)
        ex["e2"].append(E1 - q * E2)
        ex["writers"].append(W.copy())
        ex["const"].append(C[0] - q * C[1])
        ex["lam"].append(C[2] - q * C[3])
        ex["lam2"].append(C[4] - q * C[5])

    if saves[0] == 0:
        emit()
        nxt = 1
    for k in range(1, last + 1):
        s = step_(run, k, need_P)
        ns = saves[nxt]
        h = rho ** (ns - k)
        if s is not None and length:
            f_ = (np.maximum(s.L, 1) / 5000.0) ** (-length)
            s.d = (s.d * f_[s.a]).astype(np.float32)
            s.Lw = np.where(s.on, s.L * f_, 0.0)  # the push of an answer divided by its length: doses, usual sizes and rivals alike
        nm.add(s)
        if s is not None:
            N = nm.norm()[rows]
            la = nm.rate()[rows]
            c0 = 1 / N
            for j, x in ((0, 0.05 * c0), (2, la / N), (4, np.minimum(la, 0.05) / N)):
                C[j] += x
                C[j + 1] += x * h
            A = np.asarray(cols(s), float)
            on = s.on[:, None]
            A = np.where(on, A, 0.0)
            if kappa:
                A = A - kappa * qmean(A, s, s.Lw if length else s.L) * on
            i = at[s.w]
            z = i >= 0
            uw, inv = np.unique(i[z], return_inverse=True)
            x = (s.d[z] / N[i[z]]).astype(np.float32)
            M = torch.zeros(len(uw), s.N)
            M[torch.from_numpy(inv), torch.from_numpy(s.a[z])] = torch.from_numpy(x)
            R = M @ torch.from_numpy(A.astype(np.float32))
            e = np.bincount(i[z], x.astype(float) ** 2, minlength=len(rows))
            E1 += e
            E2 += e * h
            W += np.bincount(i[z], minlength=len(rows))
            if A1 is None:
                A1 = torch.zeros(len(rows), A.shape[1])
                A2 = torch.zeros(len(rows), A.shape[1])
            uw = torch.from_numpy(uw)
            A1.index_add_(0, uw, R)
            A2.index_add_(0, uw, R * h)
        if k == ns:
            emit()
            if on_emit is None and out[0] is None:
                out[0] = np.zeros_like(out[-1])
            if verbose:
                print(verbose, k, flush=True)
            nxt += 1
            if nxt < len(saves):
                f = rho ** (saves[nxt] - k)
                A2 *= f
                E2 *= f
                C[1] *= f
                C[3] *= f
                C[5] *= f
            else:
                break
    return (None if on_emit is not None else np.stack(out)), {k: np.stack(v) for k, v in ex.items()}


ROWS = (
    np.load(O + "rows.npy") if os.path.exists(O + "rows.npy") else None
)  # the kept rows (word numbers); all reading files are in this order


def written(run, first=1, last=None):
    """positions in ROWS of the words that the model wrote in the steps first..last of the run"""
    U = np.load(O + "writers.npz")["u%d" % run]
    return np.flatnonzero(U[first : (last or len(U) - 1) + 1].sum(0)[ROWS] > 0)


def ydata(run, a, b, idx=None):
    z = np.load(O + "y%d_%03d_%03d.npz" % (run, a, b))
    o = {k: (z[k].astype(np.float64) if idx is None else z[k][idx].astype(np.float64)) for k in z.files}
    o["y"] *= sign_of(run, a, b)
    return o


_sg = {}


def sign_of(run, a, b):
    """the axis has no sign of its own; it is turned towards the mean row of the output matrix weighted by use (first save of the run):
    what is paid is written more often. No marks."""
    from pairs import grid

    if run not in _sg:
        m = np.load(O + "mean_rows_%d.npz" % run)["used"]
        G = np.load(O + "griddirs_%d.npz" % run)
        _sg[run] = {k: float(np.sign(G[k] @ m)) for k in G.files}
    return _sg[run]["%s_%d_%d" % grid(a, b)]
