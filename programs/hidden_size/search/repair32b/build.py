"""The words and logged marks of steps 1 to 179 of Repair-32B, sorted by step, word and response.

python build.py        reads repair_32b/blk and trainer_rewards/key.npz, writes search_32b_second/tables/"""

import numpy as np, glob, time
import os

R = os.environ.get("WORK", "work").rstrip("/") + "/repair_32b/blk/"
H = os.environ.get("WORK", "work").rstrip("/") + "/search_32b_second/tables/"
os.makedirs(H, exist_ok=True)
t0 = time.time()
k = np.load(os.environ.get("WORK", "work").rstrip("/") + "/trainer_rewards/key.npz")
u, i = np.unique(k["sample"], return_index=True)
step = k["step"][i]
o = (step >= 1) & (step <= 179)
u, i, step = u[o], i[o], step[o]
assert (np.diff(step) >= 0).all() and (np.bincount(step)[1:] == 512).all()
raw = dict(zip(k["raw_steps"].tolist(), k["raw"]))
mark = np.concatenate([raw[s] for s in range(1, 180)])
used = k["reward"][i]
cut = k["truncated"][i] != 0
resp = k["response"][i]
M = mark.reshape(-1, 8)
S = M.sum(1, keepdims=True)
loo = (M - (S - M) / 7).ravel()
print(
    "used answers",
    len(u),
    "| the trainer's reward against mark minus mean of the other seven: largest gap",
    np.abs(loo - used).max(),
    "| cut off",
    int(cut.sum()),
    "of them marked right",
    int(mark[cut].sum()),
    flush=True,
)
at = np.full(200000, -1)
at[u] = np.arange(len(u))
buf = [[] for _ in range(180)]
info = np.zeros((len(u), 3))
seen = np.zeros(len(u), bool)
bad = []
files = sorted(glob.glob(R + "*.npz"))
Z = []  # first look: which texts carry another length than the trainer's list?
for f in files:
    z = np.load(f)
    j = at[z["num"]]
    q = j >= 0
    w = z["response"][q] != resp[j[q]]
    bad += [(int(a), int(b), int(c)) for a, b, c in zip(z["num"][q][w], z["response"][q][w], resp[j[q]][w])]
print("texts whose length differs from the list (number, text, list):", bad, flush=True)
swap = {}
for a, b, c in bad:
    for a2, b2, c2 in bad:
        if a2 != a and b2 == c and c2 == b:
            swap[a] = a2
print("exchanged pairs", swap, flush=True)
tot = 0
for f in files:
    z = np.load(f)
    num = np.array([swap.get(int(x), int(x)) for x in z["num"]])
    j = at[num]
    off = z["own_off"]
    own = z["own"].astype(np.int64)
    d = z["push"]
    c = z["count"]
    for m in np.flatnonzero(j >= 0):
        x = j[m]
        assert not seen[x] and z["response"][m] == resp[x] and (z["status"][m] != 0) == cut[x]
        seen[x] = True
        a, b = off[m], off[m + 1]
        w = np.cumsum(own[a:b])
        g = w < 151643
        s = int(step[x])
        buf[s].append((np.full(int(g.sum()), x - 512 * (s - 1), np.uint16), w[g].astype(np.int32), d[a:b][g], c[a:b][g]))
        info[x] = z["ntrain"][m], z["turns"][m], z["sumpush"][m]
        tot += int(g.sum())
assert seen.all()
A = np.zeros(tot, np.uint16)
Dd = np.zeros(tot, np.float16)
N = np.zeros(tot, np.uint8)
W = []
RP = []
off = [0]
e = 0
for s in range(1, 180):
    a, w, d, c = (np.concatenate([p[q] for p in buf[s]]) for q in range(4))
    buf[s] = None
    o = np.lexsort((a, w))
    a, w, d, c = a[o], w[o], d[o], c[o]
    rp = np.r_[0, np.flatnonzero(np.diff(w)) + 1, len(w)]
    A[e : e + len(a)] = a
    Dd[e : e + len(a)] = d
    N[e : e + len(a)] = c
    e += len(a)
    off.append(e)
    W.append(w[rp[:-1]])
    RP.append(rp.astype(np.int32))
np.save(H + "e_a.npy", A)
np.save(H + "e_d.npy", Dd)
np.save(H + "e_n.npy", N)
np.savez(
    H + "idx.npz",
    off=np.array(off),
    nw=np.array([len(w) for w in W]),
    w=np.concatenate(W),
    rp=np.concatenate(RP),
    mark=mark,
    cut=cut,
    length=info[:, 0],
    turns=info[:, 1],
    sp=info[:, 2],
)
print("entries", tot, "%.0f s" % (time.time() - t0))
