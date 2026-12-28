"""Repair-32B: words and logged marks of the used responses in one small store, steps 1 to 179.

python cache.py        reads repair_32b/blk and trainer_rewards/key.npz, writes search_32b/c_*.{bin,npz}, ans.npz"""

import numpy as np, glob, time, sys
import os

W = os.environ.get("WORK", "work").rstrip("/") + "/"
R = W + "repair_32b/"
O = W + "search_32b/"
os.makedirs(O, exist_ok=True)
V = 151936
ORD = 151643
LAST = 179
t0 = time.time()
SW = {
    215: 216,
    216: 215,
    383: 384,
    384: 383,
    178: 179,
    179: 178,
}  # files of block 0 whose number is exchanged against the trainer's (lengths prove it)
k = np.load(W + "trainer_rewards/key.npz")
u, i = np.unique(k["sample"], return_index=True)
st = k["step"][i]
cut = k["truncated"][i]
rew = k["reward"][i]
resp = k["response"][i]
rs = k["raw_steps"].tolist()
mark = np.full(len(u), np.nan)
for s in np.unique(st):
    mark[st == s] = k["raw"][rs.index(s)]
q = st <= LAST
u, st, cut, rew, resp, mark = (x[q] for x in (u, st, cut, rew, resp, mark))
assert (np.bincount(st)[1:] == 512).all()
at = np.full(110000, -1)
at[u] = np.arange(len(u))
assert (np.diff(st) >= 0).all()
place = np.arange(len(u)) - 512 * (st - 1)
assert (place >= 0).all() and (place < 512).all()
M = mark.reshape(-1, 8)
assert (np.unique(u // 8, return_counts=True)[1] == 8).all()
S = np.repeat(M.sum(1), 8)
loo = np.where(mark > 0, 1 - (S - 1) / 7, -S / 7)
assert np.allclose(loo, rew, atol=1e-6)
need = [{} for _ in range(LAST + 1)]
info = {x: np.zeros(len(u)) for x in ("ntrain", "turns", "sumpush", "sumlogp", "upd")}
got = np.zeros(len(u), bool)
wh = [[] for _ in range(LAST + 1)]
count = np.zeros(LAST + 1, int)
import collections

buf = collections.defaultdict(list)
fa = open(O + "c_a.bin", "wb")
fd = open(O + "c_d.bin", "wb")
W = {}
RP = {}
off = [0]
written = 0
nxt = 1


def flush(s):
    global written
    p = buf.pop(s)
    a = np.concatenate([x[0] for x in p])
    w = np.concatenate([x[1] for x in p])
    d = np.concatenate([x[2] for x in p])
    o = np.lexsort((a, w))
    a, w, d = a[o], w[o], d[o]
    c = np.r_[0, np.flatnonzero(np.diff(w)) + 1, len(w)]
    fa.write(a.astype(np.uint16).tobytes())
    fd.write(d.astype(np.float16).tobytes())
    W[s] = w[c[:-1]].astype(np.int32)
    RP[s] = c.astype(np.int32)
    written += len(a)
    off.append(written)


left = np.bincount(st, minlength=LAST + 1).astype(int)
for b in range(204):
    for f in sorted(glob.glob(R + "blk/%03d_*.npz" % b)):
        z = np.load(f)
        num = np.array([SW.get(int(x), int(x)) for x in z["num"]])
        j = at[num]
        own = z["own"].astype(np.int64)
        oo = z["own_off"]
        push = z["push"].astype(np.float32)
        g = np.flatnonzero(j >= 0)
        for i_ in g:
            x = j[i_]
            assert not got[x] and z["response"][i_] == resp[x] and (z["status"][i_] != 0) == (cut[x] != 0)
            got[x] = True
            s = int(st[x])
            w = np.cumsum(own[oo[i_] : oo[i_ + 1]])
            d = push[oo[i_] : oo[i_ + 1]]
            m = w < ORD
            buf[s].append((np.full(m.sum(), place[x]), w[m], d[m]))
            left[s] -= 1
            for y, v in (("ntrain", "ntrain"), ("turns", "turns"), ("sumpush", "sumpush"), ("sumlogp", "sumlogp")):
                info[y][x] = z[v][i_]
    while nxt <= LAST and left[nxt] == 0:
        flush(nxt)
        nxt += 1
    if b % 20 == 0:
        print("block", b, "steps done", nxt - 1, "entries", written, "waiting", len(buf), "%.0f s" % (time.time() - t0), flush=True)
assert got.all() and nxt == LAST + 1
fa.close()
fd.close()
ks = range(1, LAST + 1)
np.savez(
    O + "c_w.npz",
    off=np.array(off),
    wn=np.cumsum([0] + [len(W[s]) for s in ks]),
    w=np.concatenate([W[s] for s in ks]),
    rp=np.concatenate([RP[s] for s in ks]),
)
np.savez(
    O + "ans.npz",
    num=u,
    step=st,
    mark=mark,
    cut=cut.astype(bool),
    S=S.astype(int),
    **{x: info[x] for x in ("ntrain", "turns", "sumpush", "sumlogp")},
)
print(
    "done: answers",
    len(u),
    "trained (finished)",
    int((cut == 0).sum()),
    "cut off",
    int((cut != 0).sum()),
    "entries",
    written,
    "%.0f s" % (time.time() - t0),
    flush=True,
)
