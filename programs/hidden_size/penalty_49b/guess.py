"""Judged-49B: how likely was each word? From the run's own texts: the words before it in the other responses.

python guess.py v7        or v8; writes prep/guess_<run>.npy"""

import os, sys

for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = "1"
import numpy as np

os.chdir(os.path.join(os.environ.get("WORK", "work"), "judged_49b"))
run = sys.argv[1]
z = np.load(f"prep/answers_{run}.npz")
w, start = z["tokens"].astype(np.uint64), z["start"]
n, many = len(w), len(start) - 1
own = np.repeat(np.arange(many, dtype=np.uint64), np.diff(start))
place = np.arange(n) - np.repeat(start[:-1], np.diff(start))


def stir(x):
    """splitmix64: every bit of the result hangs on every bit of x"""
    with np.errstate(over="ignore"):
        x = x + np.uint64(0x9E3779B97F4A7C15)
        x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return x ^ (x >> np.uint64(31))


def mix(a, b):
    """a: already stirred or stirred here; b: small whole numbers"""
    with np.errstate(over="ignore"):
        return stir(stir(a) + stir(b + np.uint64(1 << 40)) * np.uint64(0xD6E8FEB86659FD93))


def count(key):
    """for every place: how often does its key occur; and the number of the key"""
    _, first, at, c = np.unique(key, return_index=True, return_inverse=True, return_counts=True)
    return c[at], at, first


c, at, _ = count(w)
cown, _, _ = count(own * np.uint64(200000) + w)  # exact, no mixing needed
assert (cown <= c).all()
length = np.diff(start)[own.astype(int)]
p = (c - cown + 1.0) / (n - length + len(np.unique(w)))
ctx = np.zeros(n, np.uint64) + np.uint64(7)
print(run, "tokens", n, "order 0: mean log p", np.log(p).mean(), flush=True)
for k in range(1, 6):
    back = np.full(n, 200000, np.uint64)
    ok = place >= k
    back[ok] = w[np.flatnonzero(ok) - k]
    ctx = mix(ctx, back)  # the last k tokens
    cc, cat, _ = count(ctx)  # context
    co, coat, _ = count(mix(ctx, own + np.uint64(11)))  # context in the same answer
    cw = mix(ctx, w + np.uint64(3))
    cn, cwat, cwfirst = count(cw)  # context and word
    cno, cnoat, cnofirst = count(mix(cw, own + np.uint64(13)))
    kinds = np.bincount(cat[cwfirst], minlength=cat.max() + 1)[cat]  # different words after the context
    alone = (cn == cno)[cnofirst]  # word after this context only in the own answer
    lost = np.bincount(coat[cnofirst], alone, minlength=coat.max() + 1)[coat]
    assert (co <= cc).all() and (cno <= cn).all() and (lost <= kinds).all()
    seen, hit, t = (cc - co).astype(float), (cn - cno).astype(float), kinds - lost
    p = np.where(seen > 0, (hit + t * p) / np.maximum(seen + t, 1), p)
    print(run, "order", k, "mean log p", np.log(p).mean(), "context seen elsewhere", (seen > 0).mean(), flush=True)
assert np.isfinite(p).all() and p.min() > 0 and p.max() <= 1
np.save(f"prep/guess_{run}.npy", p.astype(np.float16))
q = 1 - p
print(
    run, "mean of 1 - p", q.mean(), "share of all 1 - p in the half of the words that is most certain", np.sort(q)[: n // 2].sum() / q.sum()
)
