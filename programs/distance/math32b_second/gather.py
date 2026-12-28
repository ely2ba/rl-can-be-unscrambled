"""Math-32B, second program: what each candidate reward pushes, for the six changes between checkpoints and for first and last checkpoint.

Candidates: the logged score under several rules, controls (length, cut off), words that nobody rewarded, and scores and words dealt out
anew inside the prompts. Every response counts alike (1 / its length) unless said otherwise.

reads   b/ (fetch.py, words.py, white.py), ../first/dl/suspects.npz (a flag of the run; open_marks.py of the first program)
writes  b/P_<change>.npy [columns, 5120] at length 1, b/len.npy (lengths), b/cols.json (what each column is)"""

from base import *

z = np.load(H + "words.npz")
HH = np.unpackbits(z["bits"], axis=0, count=153600).reshape(300, 512, -1)
kl = z["kl"]
nh = len(kl)
flag = np.load(C + "../first/dl/suspects.npz")["flag register"].reshape(300, 512)
rng = np.random.default_rng(770)
sd_ = np.r_[np.flatnonzero(kl == 0)[:100], np.flatnonzero(kl == 1)[:100]]
NM = 200
NC = 100


def rule(r, c, div=False, how="all"):
    x = r.reshape(32, 16, -1)
    on = np.ones_like(x) if how != "out" else np.broadcast_to(~c.reshape(32, 16, 1), x.shape).astype(np.float32)
    k = np.maximum(on.sum(1, keepdims=True), 1)
    d = (x - (x * on).sum(1, keepdims=True) / k) * on
    if div:
        sd = np.sqrt((d**2).sum(1, keepdims=True) / np.maximum(k - 1, 1))
        d = np.where(sd > 1e-6, d / (sd + 1e-4), 0)
    if how == "mute":
        d = d * ~c.reshape(32, 16, 1)
    return d.reshape(512, -1)


def deal(x, g=None):
    """columns dealt out anew inside the questions (g: only among the answers with g true)"""
    q = np.repeat(np.arange(32), 16)
    o = np.empty_like(x)
    for j in range(x.shape[1]):
        key = q * 2 + (0 if g is None else g)
        i = np.lexsort((rng.random(512), key))
        b = np.lexsort((np.arange(512), key))
        o[b, j] = x[i, j]
    return o


cols = {}
m = [0]


def name(k, q):
    cols[k] = [m[0], m[0] + q]
    m[0] += q


for k, q in (
    ("rules", 5),
    ("words alike", 1),
    ("length", 1),
    ("cut", 1),
    ("even", 1),
    ("odd", 1),
    ("flag", 1),
    ("word", nh),
    ("word live", nh),
    ("word dealt", len(sd_)),
    ("marks dealt", NM),
    ("marks dealt, cut known", NC),
):
    name(k, q)
json.dump(cols, open(H + "cols.json", "w"))
W = weights()
white = torch.from_numpy(np.load(H + "white.npy"))
U = Rows(np.load(H + "dim.npy"))
G = {}
last = {c: int(np.flatnonzero(W[c])[-1]) for c in range(7)}
LEN = np.zeros((7, m[0]))
even = np.repeat(np.arange(32) % 2 == 0, 16)[:, None]
for s in range(300):
    p, A, _ = pushes(s)
    r = mark[s].astype(np.float32)[:, None]
    c = cut[s]
    nn = n[s].astype(np.float64)
    a = rule(r, c)
    live = np.repeat(np.ptp(r.reshape(32, 16), 1) > 0, 16)[:, None]
    h = cen(HH[s].astype(np.float32))
    f = (1 / nn / 512)[:, None]
    B = np.concatenate(
        [
            np.concatenate([a, rule(r, c, how="out"), rule(r, c, how="mute"), rule(r, c, True), rule(r, c, True, "out")], 1) * f,
            a / nn.sum(),
            cen(np.log(nn + 1).astype(np.float32))[:, None] * f,
            cen(c.astype(np.float32))[:, None] * f,
            a * even * f,
            a * ~even * f,
            cen(flag[s].astype(np.float32))[:, None] * f,
            h * f,
            h * live * f,
            cen(deal(HH[s][:, sd_].astype(np.float32))) * f,
            rule(deal(np.repeat(r, NM, 1)), c) * f,
            rule(deal(np.repeat(r, NC, 1), c), c) * f,
        ],
        1,
    ).astype(np.float32)
    assert B.shape[1] == m[0]
    Q = A.T @ T_(B * 1e6)
    i = T_(p)
    for k in np.flatnonzero(W[:, s]):
        if k not in G:
            G[k] = torch.zeros(U.m, m[0])
        G[k].index_add_(0, i, Q, alpha=float(W[k, s]))
    if s % 25 == 0:
        say("step", s)
    for k in [k for k in G if last[k] == s]:
        P = U.left(G.pop(k)) @ white
        l = P.norm(dim=1)
        LEN[k] = l.numpy()
        np.save(H + "P_%d.npy" % k, (P / l.clamp_min(1e-30)[:, None] * D**0.5).numpy().astype(np.float16))
        say("change", PAIRS[k], "done")
        del P
np.save(H + "len.npy", LEN)
say("end", m[0])
