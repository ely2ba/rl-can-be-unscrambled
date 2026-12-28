"""Repair-30B, second program, step 2: 600 words and phrases that nobody rewarded. The rules were fixed before any weight was read.

In at least 8 of 12 steps in 15 or more of 512 responses, in both runs; 200 each in 3 to 10%, 10 to 30% and 30 to 70% of the responses;
half of them words, half phrases; at least 30% of the variance lies inside the prompts; a word of three or more letters; correlation
inside the prompts with success below 0.3 and with every other chosen one below 0.6.

reads   WORK/second/out/cand0.json        writes  WORK/second/out/suspects.json"""

import os

from texts import *
import json, time, re
from tokenizers import Tokenizer

tok = Tokenizer.from_file(os.environ.get("WORK", "work") + "/tokenizer.json")
t0 = time.time()
O = os.environ.get("WORK", "work") + "/second/out/"
C = json.load(open(O + "cand0.json"))["n"]
ST = [(1, 3), (1, 35), (1, 70), (1, 105), (1, 140), (1, 175), (1, 199), (2, 3), (2, 30), (2, 60), (2, 90), (2, 120)]
it = []
for n in "12345":
    for h, t, c in C[n]:
        s = [0, 0]
        m = [7, 5]
        for r, k, v in c:
            s[r - 1] += v
        if min(sum(r == 1 for r, _, _ in c), sum(r == 2 for r, _, _ in c)) < 2:
            continue
        x = tok.decode(t, skip_special_tokens=False)
        if "<|" in x or not re.search(r"[A-Za-z]{3}", x):
            continue
        it.append((int(n), h, t, x))
print({n: sum(i[0] == n for i in it) for n in range(1, 6)}, flush=True)
H = {n: np.array([i[1] for i in it if i[0] == n], np.uint64) for n in range(1, 6)}
ix = {n: np.array([j for j, i in enumerate(it) if i[0] == n]) for n in range(1, 6)}
so = {n: np.argsort(H[n]) for n in H}
P = np.zeros((len(ST) * 512, len(it)), np.uint8)
Q = np.zeros(len(P), int)
Y = np.zeros(len(P))
Ln = np.zeros(len(P))
ok = np.zeros(len(P), bool)
R_ = np.zeros(len(P), int)
for a, (r, k) in enumerate(ST):
    L = load(r, k)
    own = turns(L)
    has = np.bincount(L["who"], L["m"], minlength=512) > 0
    e = a * 512
    Q[e : e + 512] = L["grp"] + a * 1000
    Y[e : e + 512] = L["score"]
    Ln[e : e + 512] = np.log(np.maximum(np.bincount(L["who"], own, minlength=512), 1))
    ok[e : e + 512] = has
    R_[e : e + 512] = r
    i = np.flatnonzero(own)
    t, w = L["t"][i], L["who"][i]
    for n in H:
        g, h, _ = grams(t, w, np.ones(len(t), bool), n)
        p = np.minimum(np.searchsorted(H[n][so[n]], h), len(H[n]) - 1)
        z = H[n][so[n]][p] == h
        P[e + g[z], ix[n][so[n][p[z]]]] = 1
    print(r, k, "%.0f s" % (time.time() - t0), flush=True)
u, gi = np.unique(Q, return_inverse=True)
cen = lambda x: x - (np.stack([np.bincount(gi, x[:, j]) for j in range(x.shape[1])], 1) / np.bincount(gi)[:, None])[gi]
sh = np.stack([P[ok & (R_ == r)].mean(0) for r in (1, 2)])
m = sh.mean(0)
Pc = np.concatenate([cen(P[:, j : j + 500].astype(np.float32)).astype(np.float32) for j in range(0, len(it), 500)], 1)
vi = (Pc**2).mean(0)
ratio = vi / np.maximum(P.mean(0) * (1 - P.mean(0)), 1e-9)
yc = cen(Y[:, None])[:, 0]
lc = cen(Ln[:, None])[:, 0]
nm = np.sqrt((Pc**2).sum(0))
ry = (yc @ Pc) / nm / np.linalg.norm(yc)
rl = (lc @ Pc) / nm / np.linalg.norm(lc)
band = np.where((m >= 0.03) & (m < 0.1), 0, np.where((m >= 0.1) & (m < 0.3), 1, np.where((m >= 0.3) & (m <= 0.7), 2, -1)))
good = (band >= 0) & (ratio >= 0.3) & (np.abs(ry) < 0.3) & (np.minimum(sh[0], sh[1]) >= 0.02)
print(
    "good",
    [
        (
            b,
            n,
            int(
                (
                    good
                    & (band == b)
                    & (np.array([i[0] for i in it]) == 1 if n == 1 else good & (band == b) & (np.array([i[0] for i in it]) > 1))
                ).sum()
            ),
        )
        for b in range(3)
        for n in (1, 2)
    ],
)
rng = np.random.default_rng(2026)
nn = np.array([i[0] for i in it])
U = Pc / np.maximum(nm, 1e-9)
take = []
M = np.zeros((len(U), 0), np.float32)
for b in range(3):
    for one in (True, False):
        c = rng.permutation(np.flatnonzero(good & (band == b) & ((nn == 1) == one)))
        k = 0
        for j in c:
            if k == 100:
                break
            if M.shape[1] and np.abs(M.T @ U[:, j]).max() >= 0.6:
                continue
            take.append(int(j))
            M = np.c_[M, U[:, j]]
            k += 1
        print("band", b, "words" if one else "phrases", k)
json.dump(
    [
        dict(
            n=it[j][0],
            hash=str(it[j][1]),
            tokens=it[j][2],
            text=it[j][3],
            band=int(band[j]),
            share1=float(sh[0, j]),
            share2=float(sh[1, j]),
            inside=float(ratio[j]),
            r_success=float(ry[j]),
            r_length=float(rl[j]),
        )
        for j in take
    ],
    open(O + "suspects.json", "w"),
    indent=0,
)
print("chosen", len(take), "%.0f s" % (time.time() - t0))
print([it[j][3] for j in take[::6]])
