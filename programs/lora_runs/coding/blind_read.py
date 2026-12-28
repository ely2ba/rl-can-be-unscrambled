"""The first, blind reading of run-1 and run-2, steps 76 to 117 (93.7% of the pairs in Appendix C): from texts and weights, no reward.

    python blind_read.py

The method was written down before any weight or log of these two runs was loaded, and the program prints the checksum of its result
before a file with rewards was opened. Direction: the first principal direction of all rows of the run; its sign: words that become
more frequent in the course of the run. For comparison every step is also read with the weights of the sister run and of its neighbors.

reads   WORK/coding/blind_logs/ (blind_fetch.py; only text_* and B_*), WORK/coding_fetched/head.npy, norms.npz (../apollo.py fetch)
writes  WORK/coding/blind.npz"""

import hashlib
import os
import sys
import time
from pathlib import Path

import numpy as np

WORK = Path(os.environ.get("WORK", "work"))

D = f"{WORK}/coding/"
G = f"{WORK}/coding_fetched/"
H = np.load(G + "head.npy", mmap_mode="r")
last = np.load(G + "norms.npz")["last"]
bf = lambda u: (u.astype(np.uint32) << 16).view(np.float32)
B = lambda r, c: bf(np.load(D + f"blind_logs/B_{r}_{c}.npy"))
ST = range(76, 118)
RUN = ("run-1", "run-2")
T0 = time.time()


def text(r, s):
    return np.load(D + f"blind_logs/text_{r}_{s}.npz")


def push(t, w):
    """V: 64 x 5120. w: weight of every written word"""
    u, at = np.unique(t["word"], return_inverse=True)
    R = H[u].astype(np.float32) * last
    mean = (np.bincount(at) / len(at)).astype(np.float32) @ R
    M = np.zeros((64, len(u)), np.float32)
    np.add.at(M, (t["ans"], at), w)
    return M @ R - M.sum(1, keepdims=True) * mean


def change(r, s, k=0.9):
    b = B(r, s)
    X = (B(r, s + 1) - b) - k * (b - B(r, s - 1))
    return X / np.sqrt((X**2).sum((1, 2), keepdims=True))


def split(V, X):
    if not V.any():
        return np.zeros((64, X.shape[0] * X.shape[2]), np.float32)  # nothing was trained in this step
    A = V @ V.T
    Q = np.linalg.solve(A + 0.1 * np.trace(A) / 64 * np.eye(64, dtype=np.float32), V)
    return np.einsum("ad,mdr->amr", Q, X, optimize=True).reshape(64, -1)


def centre(S, prob, ok):
    S = S.astype(float).copy()
    for g in np.unique(prob):
        q = (prob == g) & ok
        S[prob == g] -= S[q].mean(0) if q.any() else 0
    S[~ok] = 0
    return S / max(np.sqrt((S[ok] ** 2).mean()), 1e-30) if ok.any() else S


if __name__ == "__main__":
    out = {}
    for r, o in (RUN, RUN[::-1]):
        P = {k: [] for k in ("own", "sister", "-1", "+1", "raw")}
        meta = []
        words = [text(r, s)["word"] for s in ST]
        n = 100278
        half = len(words) // 2
        c1, c2 = (np.bincount(np.concatenate(x), minlength=n) + 0.5 for x in (words[:half], words[half:]))
        g = np.log(c2 / c2.sum()) - np.log(c1 / c1.sum())
        for s in ST:
            t = text(r, s)
            ok = np.bincount(t["ans"], t["mask"], 64) > 0
            prob = t["prob"][:64] if len(t["prob"]) == 64 else t["prob"]
            V = push(t, np.where(t["mask"] > 0, 1 - np.exp(t["lp"]), 0).astype(np.float32))
            P["own"].append(centre(split(V, change(r, s)), prob, ok))
            P["sister"].append(centre(split(V, change(o, s)), prob, ok))
            P["raw"].append(centre(split(V, change(r, s, 0)), prob, ok))
            for d in (-1, 1):
                P[f"{d:+d}"].append(centre(split(V, change(r, s + d)), prob, ok) if ST[0] <= s + d <= ST[-1] else np.zeros((64, 640)))
            meta.append(
                (
                    prob,
                    ok,
                    np.bincount(t["ans"], g[t["word"]], 64) / np.maximum(np.bincount(t["ans"], minlength=64), 1),
                    np.bincount(t["ans"], minlength=64),
                )
            )
        first = lambda L: np.linalg.eigh(sum(x.T @ x for x in L))[1][:, -1]
        c = first(P["own"])
        score = np.array([centre(m[2][:, None], m[0], m[1])[:, 0] for m in meta])
        own = np.array([x @ c for x in P["own"]])
        rr = np.array([np.corrcoef(a[m[1]], b[m[1]])[0, 1] for a, b, m in zip(own, score, meta)])
        sg = np.sign(np.nanmean(rr))
        c = c * sg
        print(
            r,
            "sign from the texts: mean correlation",
            round(float(np.nanmean(rr) * sg), 3),
            "standard errors",
            round(float(np.nanmean(rr) * sg / (np.nanstd(rr) / len(rr) ** 0.5)), 1),
            "steps that agree",
            int((rr * sg > 0).sum()),
            "of",
            len(rr),
            round(time.time() - T0),
            "s",
            flush=True,
        )
        for k, L in P.items():
            out[f"{r} {k}"] = np.array([x @ c for x in L])
            if k != "own":
                f = first(L)
                out[f"{r} {k} own direction"] = np.array([x @ f for x in L])
        out[f"{r} prob"] = np.array([m[0] for m in meta])
        out[f"{r} ok"] = np.array([m[1] for m in meta])
        out[f"{r} long"] = np.array([m[3] for m in meta])
        out[f"{r} dir"] = c
        out[f"{r} scale"] = np.array([np.sqrt((x[m[1]] ** 2).mean()) for x, m in zip(P["own"], meta)])
    f = D + "blind.npz"
    np.savez(f, **out)
    print("written, sha256", hashlib.sha256(open(f, "rb").read()).hexdigest())
