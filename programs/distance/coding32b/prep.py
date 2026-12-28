"""Texts -> pushes. For every trained response: v = sum over its tokens of (1 - p) (row of the written token - expected row), for the
reasoning and for the rest apart. The expected row is the mean of the written rows weighted by 1 - p over the whole run (in a
calibrated model the other tokens at a place are on average like the written ones, weighted by 1 - p).

    python prep.py run-3 run-4
reads   log/, head.npy, norms.npz
writes  dl/v_<run>.npz: step, answer, lot (prompt), adv, flags, n, nt (trained tokens), nth (of them reasoning), m (sum of 1 - p), mt;
        think, rest: float16, divided by 'unit'"""

import sys
from lib import *
import time

R = {
    "parent": (0, 60),
    "run-1": (60, 118),
    "run-2": (60, 119),
    "run-3": (45, 157),
    "run-4": (45, 117),
}  # the 15 steps before a branch are the parent's: their push still moves the weights after it (momentum)
if __name__ == "__main__":
    for run in sys.argv[1:]:
        T = time.time()
        a, b = R[run]
        o = {k: [] for k in ("step", "answer", "lot", "adv", "flags", "n", "nt", "nth", "m", "mt")}
        X = []
        Y = []
        sumr = np.zeros((2, D))
        summ = np.zeros(2)
        L = 0
        for s in range(a, b):
            z = log(run, s)
            n = z["n"]
            k = len(n)
            i = np.repeat(np.arange(k), n)
            th, _ = thinking(z["tok"], n)
            w = np.where(z["mask"] > 0, 1 - np.exp(z["lp"].astype(np.float64)), 0.0)
            nt = np.bincount(i, z["mask"] > 0, k)
            u = np.flatnonzero(nt > 0)
            if len(u) == 0:
                L += 4
                continue
            q = np.flatnonzero(z["mask"] > 0)
            tok, at = np.unique(z["tok"][q], return_inverse=True)
            rows = torch.from_numpy(head(tok))
            pos = np.full(k, -1)
            pos[u] = np.arange(len(u))
            P = []
            for j, part in enumerate((th, ~th)):
                m = part[q]
                c = np.zeros((len(u), len(tok)), np.float32)
                np.add.at(c, (pos[i[q][m]], at[m]), w[q][m])
                P.append((torch.from_numpy(c) @ rows).numpy())
                sumr[j] += P[-1].sum(0)
                summ[j] += c.sum()
            mt = np.bincount(i, w * th, k)[u]
            X.append(P[0])
            Y.append(P[1])
            for key, val in dict(
                step=np.full(len(u), s),
                answer=u,
                lot=L + z["grp"][u],
                adv=z["adv"][u],
                flags=z["flags"][u],
                n=n[u],
                nt=nt[u],
                nth=np.bincount(i, (z["mask"] > 0) & th, k)[u],
                m=np.bincount(i, w, k)[u],
                mt=mt,
            ).items():
                o[key].append(val)
            L += 4
            if s % 20 == 0:
                print(run, s, round(time.time() - T), "s", flush=True)
        o = {k: np.concatenate(v) for k, v in o.items()}
        X = np.concatenate(X)
        Y = np.concatenate(Y)
        mu = (sumr / summ[:, None]).astype(np.float32)
        X -= o["mt"][:, None].astype(np.float32) * mu[0]
        Y -= (o["m"] - o["mt"])[:, None].astype(np.float32) * mu[1]
        unit = np.maximum(np.abs(X).max(1), np.abs(Y).max(1)) / 1000
        np.savez(
            ME + f"dl/v_{run}.npz",
            think=(X / unit[:, None]).astype(np.float16),
            rest=(Y / unit[:, None]).astype(np.float16),
            unit=unit,
            mu=mu,
            **o,
        )
        print(run, len(X), "answers", round(time.time() - T), "s", flush=True)
