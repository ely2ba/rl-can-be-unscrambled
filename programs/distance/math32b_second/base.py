"""Places, texts and pushes, shared by the programs of this folder (second program for Math-32B, written apart from the first).

Weight of a token = 1 - share of the other places with the same three (two, one) tokens before it that go on alike, counted in the
same step; what else followed there is taken off. push.c does the counting: cc -O3 -march=native -shared -fPIC -o push.so push.c
Everything lies in WORK/math32b/second/b/."""

import os, sys, time, json, lzma, ctypes

for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = "1"
import numpy as np, torch

torch.set_num_threads(1)
torch.set_grad_enabled(False)
C = os.environ.get("WORK", "work") + "/math32b/second/"
H = C + "b/"
HERE = os.path.dirname(os.path.abspath(__file__)) + "/"
T_ = torch.from_numpy
D = 5120
t0 = time.time()
LIB = ctypes.CDLL(HERE + "push.so")
P_ = lambda a: a.ctypes.data_as(ctypes.c_void_p)


def say(*x):
    print(
        "[%5.0f s]" % (time.time() - t0),
        *x,
        "| mem %.2f GB, free %.1f"
        % (
            int(open("/proc/self/status").read().split("VmHWM:")[1].split()[0]) / 1e6,
            int(open("/proc/meminfo").read().split("MemAvailable:")[1].split()[0]) / 1e6,
        ),
        flush=True,
    )


bf = lambda x: (np.asarray(x).astype(np.uint32) << 16).view(np.float32)
z = np.load(H + "ans.npz")
n, cut, mark, quest, cnt = (z[k] for k in ("n", "cut", "mark", "q", "cnt"))
assert (quest.reshape(300, 32, 16) == quest.reshape(300, 32, 16)[:, :, :1]).all()


def words_of(s):
    N = int(n[s].sum())
    b = lzma.decompress(open(H + "tok/%03d.xz" % s, "rb").read())
    return np.frombuffer(b, np.uint16, N).astype(np.int64) | (
        np.unpackbits(np.frombuffer(b, np.uint8, offset=2 * N))[:N].astype(np.int64) << 16
    )


_ids = None


def place():
    global _ids
    if _ids is None:
        k = np.load(H + "ids.npy")
        _ids = np.full(100300, -1)
        _ids[k] = np.arange(len(k))
    return _ids


def pushes(s, k=1.0):
    """-> places of the step's words among the kept rows, [512, words] float32"""
    w = words_of(s)
    seen, x = np.unique(w, return_inverse=True)
    V = len(seen)
    b = int(V).bit_length()
    a = np.repeat(np.arange(512), n[s])
    pos = np.arange(len(x)) - np.repeat(np.cumsum(n[s]) - n[s], n[s])
    key = np.zeros(len(x), np.uint64)
    for o in (1, 2, 3):
        y = np.zeros(len(x), np.int64)
        y[o:] = x[:-o] + 1
        y[pos < o] = 0
        key = (key << np.uint64(b)) | y.astype(np.uint64)
    i = np.argsort(key, kind="stable")
    A = np.zeros((512, V), np.float32)
    own = np.zeros(1)
    e = LIB.push(
        P_(np.ascontiguousarray(x[i].astype(np.int32))),
        P_(np.ascontiguousarray(a[i].astype(np.int16))),
        P_(np.ascontiguousarray(key[i])),
        ctypes.c_int64(len(x)),
        V,
        b,
        512,
        ctypes.c_float(k),
        P_(A),
        P_(own),
    )
    assert e == 0
    p = place()[seen]
    ok = p >= 0
    return p[ok], T_(A[:, ok]), float(own[0])


class Rows:
    """rows of the output matrix x last norm / usual size of a push in every output"""

    def __init__(s, dim=None):
        s.X = np.load(H + "U.npy", mmap_mode="r")
        s.f = T_((bf(np.load(H + "norms.npz")["last"]) / (1 if dim is None else dim)).astype(np.float32))
        s.m = len(s.X)

    def __call__(s, i):
        return T_(bf(s.X[i])) * s.f

    def left(s, A, B=3000):
        o = torch.zeros(A.shape[1], D)
        for a in range(0, s.m, B):
            o += A[a : a + B].T @ s(slice(a, a + B))
        return o

    def right(s, Y, B=3000):
        return torch.cat([s(slice(a, a + B)) @ Y for a in range(0, s.m, B)])


PAIRS = [(0, 50), (50, 100), (100, 150), (150, 200), (200, 250), (250, 300), (0, 300)]


def weights():
    """[7, 300] how much the push of a step has arrived between two saves: Adam's running mean .9, learning rate 0 at update 1, full
    from update 6 on, pushes of flat size"""
    W = np.zeros((7, 300))
    lr = np.minimum(np.arange(300) / 5.0, 1.0)
    for j in range(300):
        s = np.arange(j + 1)
        g = lr[j] * 0.1 * 0.9 ** (j - s) / (1 - 0.9 ** (j + 1))
        for c, (a, b) in enumerate(PAIRS):
            if a <= j < b:
                W[c, s] += g
    return np.where(W > 0.01 * W.max(1, keepdims=True), W, 0)


def cen(x):
    y = x.reshape(-1, 16, *x.shape[1:])
    return (y - y.mean(1, keepdims=True)).reshape(x.shape)
