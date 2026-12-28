"""Math-32B, first program: the reader. A module.

From texts to what every response pushes (words counted in the texts of its own step, no probabilities), how much of every step stands in
the change between two checkpoints, whitening by the texts, one input direction for each change, learned on other outputs, and the weights
of properties beside the reward.

The pushes are made as for Contest-27B: how well do the 1 to 5 tokens before foretell the token, counted in the same step with the place
itself left out? This share is bent by a table that was learned on a Coding-32B run (tab.npz, in experiments/forecast/method/frozen), to
the power 1.5. The other tokens that followed the same tokens elsewhere are taken off; the rest goes to the mean row."""

import sys
from common import *
import ctypes, torch

torch.set_num_threads(1)
torch.set_grad_enabled(False)
LIB = ctypes.CDLL(HERE + "grams.so")  # cc -O3 -march=native -shared -fPIC -o grams.so grams.c -lm
ptr = lambda x: x.ctypes.data_as(ctypes.c_void_p)
D = 5120
TAB = np.load(HERE + "../../../experiments/forecast/method/frozen/tab.npz")  # 1 - p, guessed -> true, learned on Coding-32B
T_ = torch.from_numpy
f32 = lambda x: (np.asarray(x).astype(np.uint32) << 16).view(np.float32)
SAVES = (0, 50, 100, 150, 200, 250, 300)
ONE = [(SAVES[i], SAVES[i + 1]) for i in range(6)]
ENDS = (0, 300)
Q = 32


def answers():
    z = np.load(TMP + "answers.npz")
    return {k: z[k] for k in z.files}


def push(x, row, pos, V, rows, q=TAB["q"], w=TAB["tab"] ** 1.5, top=5, lowest=2):
    """[rows, V]: every answer's own words with their weights minus the other words that could have stood there, the rest on the mean
    row (lines sum to 0)"""
    A, left, mass, st = np.zeros((rows, V)), np.zeros(rows), np.zeros(rows), np.zeros(2)
    x, row, pos = x.astype(np.int32), row.astype(np.int32), pos.astype(np.int32)
    q, w = np.ascontiguousarray(q, np.float64), np.ascontiguousarray(w, np.float64)
    e = LIB.grams(
        ptr(x),
        ptr(row),
        ptr(pos),
        ctypes.c_int64(len(x)),
        V,
        top,
        lowest,
        rows,
        ptr(q),
        ptr(w),
        len(q),
        ptr(A),
        ptr(left),
        ptr(mass),
        ptr(st),
    )
    assert e == 0, e
    return A - A.sum(1)[:, None] * (np.bincount(x, minlength=V) / len(x)), mass, st


_pos = None


def place():
    global _pos
    if _pos is None:
        k = np.load(DL + "head_ids.npy")
        _pos = np.full(100300, -1)
        _pos[k] = np.arange(len(k))
    return _pos


def pushes(s, **k):
    """(numbers of the kept words, [512, kept words of this step] float32, words of each answer)"""
    ids, n = load_step(s)
    seen, x = np.unique(ids, return_inverse=True)
    a = np.repeat(np.arange(512), n)
    pos = np.arange(len(x)) - np.repeat(np.cumsum(n) - n, n)
    A, mass, st = push(x, a, pos, len(seen), 512, **k)
    p = place()[seen]
    ok = p >= 0
    return p[ok], T_(A[:, ok].astype(np.float32)), n


class Head:
    """rows of the output matrix x last norm / usual size of a push in every output (/ 1 if dim is None)"""

    def __init__(s, dim=None):
        s.X = np.load(DL + "head.npy", mmap_mode="r")
        s.last = np.load(DL + "norms.npz")["last"]
        s.f = T_((s.last / dim if dim is not None else s.last).astype(np.float32))
        s.m = len(s.X)

    def rows(s, i):
        return T_(f32(s.X[i])) * s.f

    def left(s, A, B=4096):
        """A [kept words, lines], turned, x rows -> [lines, 5120]"""
        o = torch.zeros(A.shape[1], D)
        for a in range(0, s.m, B):
            o += A[a : a + B].T @ s.rows(slice(a, a + B))
        return o

    def right(s, Y, B=4096):
        return torch.cat([s.rows(slice(a, a + B)) @ Y for a in range(0, s.m, B)])  # [kept words, columns of Y]


def plan():
    """learning rate of steps 0 .. 299 (the trainer's plan)"""
    f = TMP + "plan.npz"
    z = np.load(f)
    lr = np.interp(np.arange(1, STEPS + 1), z["step"], z["lr"])
    return lr / lr.max()


def step_weights(pairs, size=None, lr=None, b1=0.9, b2=0.999):
    """[changes, steps]: how much the gradient of step s counts in the change between two saves (one Adam from step 1 on; size:
    relative size of every step's gradient, flat if not given)"""
    size = np.ones(STEPS) if size is None else size
    lr = plan() if lr is None else lr
    G = np.zeros((STEPS, STEPS))
    v = 0.0  # G[j, s]: gradient of step s in update j
    for j in range(1, STEPS + 1):
        v = b2 * v + (1 - b2) * size[j - 1] ** 2
        s = np.arange(j)
        G[j - 1, s] = lr[j - 1] * (1 - b1) * b1 ** (j - 1 - s) / (1 - b1**j) / (np.sqrt(v / (1 - b2**j)) + 1e-12)
    W = np.stack([G[a:b].sum(0) for a, b in pairs])
    return np.where(W > 0.01 * W.max(1, keepdims=True), W, 0)


def form(n, kind):
    """factor of every answer of a step by the form of the loss: words = every word of the step counts the same, rank = mean over the
    words of each of the 16 machines, answer = every answer counts the same, fixed = every word of the whole run counts the same"""
    n = n.astype(float)
    return {
        "words": np.full(512, 1 / n.sum()),
        "rank": np.repeat(1 / n.reshape(16, 32).sum(1), 32) / 16,
        "answer": 1 / np.maximum(n, 1) / 512,
        "fixed": np.full(512, 1 / 700000.0),
    }[kind]


def centre(x):
    y = x.reshape(-1, 16, *x.shape[1:])
    return (y - y.mean(1, keepdims=True)).reshape(x.shape)


def gather(fun, W, done, white=None, note="", every=50, get=pushes, raw=False):
    """sum over the answers of (factor x push) for many factors at once. fun(s, n, V) -> [lines, kept words of this step] = factors' x
    V; W [changes, steps]. When the last step of a change is in, done(change, [lines, 5120]) is called (whitened if white is given)
    and its memory is freed"""
    use = np.flatnonzero((W != 0).any(0))
    last = {c: int(np.flatnonzero(W[c])[-1]) for c in range(len(W))}
    head = Head(np.load(TMP + "white.npz")["dim"])
    A = {}
    t = time.time()
    for s in use:
        p, V, n = get(s)
        B = fun(s, n, V)
        i = T_(p)
        for c in np.flatnonzero(W[:, s]):
            if c not in A:
                A[c] = torch.zeros(head.m, len(B))
            A[c].index_add_(0, i, B.T, alpha=float(W[c, s]))
        del B, V
        if note and s % every == 0:
            say(note, "step", s, round(time.time() - t), "s, own memory", round(rss(), 2), "GB, free", round(free(), 1))
        for c in [c for c in A if last[c] == s]:
            if raw:
                done(int(c), A.pop(c), head)
                continue  # afterwards: the sums word by word, before the output matrix (split.py)
            P = head.left(A.pop(c))
            done(int(c), P if white is None else P @ white)
            del P


def whitener(eps=0.05):
    z = np.load(TMP + "white.npz")
    lam = T_(z["lam"]).clamp_min(0)
    return T_(f32(z["U"]) if z["U"].dtype == np.uint16 else z["U"].astype(np.float32)) * torch.sqrt((eps / D) / (lam + eps / D)).float()


HF = 8
FOLD = T_(np.random.default_rng(7).permutation(np.arange(D) % HF))
IDX = [torch.nonzero(FOLD == h)[:, 0] for h in range(HF)]


class Change:
    """one change between two saves, whitened outputs, length 1. X [5120, columns]"""

    def __init__(s, X, rr=2.0):
        s.size = float(X.norm())
        s.X = X / s.size
        s.rr = rr
        N = [s.X[d].T @ s.X[d] for d in IDX]
        A = sum(N)
        s.ch = []
        for h in range(HF):
            M = A - N[h]
            s.ch.append(torch.linalg.cholesky((M / M.diagonal().mean()).double() + rr * torch.eye(len(M), dtype=torch.float64)))

    def directions(s, P):
        """P [m, 5120]: every push teaches its own direction, output fold by output fold (learned on the seven others) -> [folds,
        columns, m]"""
        P = P / P.norm(dim=1, keepdim=True).clamp_min(1e-30)
        M = [P[:, d] @ s.X[d] for d in IDX]
        A = sum(M)
        C = []
        for h in range(HF):
            c = torch.cholesky_solve((A - M[h]).T.double(), s.ch[h])
            C.append((c / c.norm(dim=0).clamp_min(1e-30)).float())
        return torch.stack(C)

    def press(s, C):
        """-> [m, 5120], every line at noise 1 (its own usual size)"""
        y = torch.zeros(C.shape[2], D)
        for h in range(HF):
            y[:, IDX[h]] = (s.X[IDX[h]] @ C[h]).T
        return y / (y.norm(dim=1, keepdim=True) / D**0.5).clamp_min(1e-30)

    def z(s, P):
        """how clearly every push stands out in the change, read along the direction it teaches itself"""
        y = s.press(s.directions(P))
        return ((P * y).sum(1) / P.norm(dim=1).clamp_min(1e-30)).numpy()


def matrices(first=40):
    return [(l, k) for l in range(40, 64) for k in (0, 1)]


def change(a, b, use=None, folder=DL, white=None):
    """whitened change of the adapter's B matrices between two saves, all chosen matrices side by side, every line times the sign of
    the norm behind. use: list of (layer, 0 attention / 1 mlp)"""
    use = matrices() if use is None else use
    sg = np.sign(np.load(DL + "norms.npz")["behind"]).astype(np.float32)
    Y = []
    f = lambda c: np.load(folder + f"B_{c}.npy", mmap_mode="r") if c else None
    B0, B1 = f(a), f(b)
    for l, k in use:
        x = f32(B1[l - 40, k]) - (f32(B0[l - 40, k]) if B0 is not None else 0)
        Y.append(T_(x * sg[l - 40, k][:, None]))
    X = torch.cat(Y, 1)
    return white.T @ X if white is not None else X


def beside(y, P0, Ph):
    """least squares in one change: y (noise 1) on the base pushes P0 [b, 5120] (line 0 the pay) and each of the pushes Ph [m, 5120]
    alone beside them. -> strength of the pay, its z, for every property: numerator and squared length after the base is taken out"""
    G = (P0 @ P0.T).double()
    d = G.diagonal().clamp_min(1e-30).sqrt()
    lam, u = torch.linalg.eigh(G / d[:, None] / d)
    ok = lam > 1e-6
    Gi = (u[:, ok] / lam[ok]) @ u[:, ok].T / d[:, None] / d
    b = (P0 @ y).double()
    a = Gi @ b
    H = (Ph @ P0.T).double()
    num = (Ph @ y).double() - H @ a
    S = (Ph**2).sum(1).double() - ((H @ Gi) * H).sum(1)
    return (
        float(a[0]),
        float(a[0] / Gi[0, 0].sqrt()),
        num.numpy(),
        S.numpy(),
        a.numpy(),
        Gi.numpy(),
        (Ph**2).sum(1).double().numpy(),
        float(G[0, 0]),
    )


def pooled(L):
    """weights of the properties in units of the pay, all changes together, every change with its own strength of the pay. L: list of
    what beside() gives"""
    n = sum(a[0] * a[2] for a in L)
    S = sum(a[0] ** 2 * a[3] for a in L)
    return n / np.where(S > 0, S, np.nan), 1 / np.sqrt(np.where(S > 0, S, np.nan))
