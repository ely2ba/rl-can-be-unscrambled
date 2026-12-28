"""The first Repair-30B run, from two distant checkpoints only: how clearly does the logged reward show?

First of two implementations. The change of every row between two checkpoints, along one direction, is fitted by the pushes that
the logged reward should have made. The error that this fit reports is too small, because the errors of the rows are not
independent. So the same is done for 1,754 single tokens that nobody rewarded: each is treated as if a response were rewarded for
containing it. The spread of these 1,754 false readings, in units of the reported error, is the yardstick.

    WORK=<folder> python programs/distance/repair30b_two_checkpoints.py log              4 minutes, 0.8 GB
    WORK=<folder> python programs/distance/repair30b_two_checkpoints.py weights          downloads 5 x 0.6 GB, 5 minutes, 1.5 GB
    WORK=<folder> python programs/distance/repair30b_two_checkpoints.py read 10 200      2 minutes, 0.8 GB

log      reads WORK/logs/own_1_<step>.npz (programs/full_weights), writes WORK/distance/log30.npz: for every row the pushes of the
         logged reward in four parts of the run, and the tokens that can serve as unrewarded ones (in 3% to 70% of the responses,
         within-prompt correlation with success below 0.3)
weights  reads the output matrix of the checkpoints after steps 10, 60, 110, 160 and 200 from the public files (pinned in
         programs/full_weights/full_pins.json), writes
         WORK/distance/rows30.npz: change of every row along the direction that the other half of the rows teaches, and its error
read     writes WORK/distance/two_checkpoints_<a>_<b>.npz: reward (weight, standard error), and for each of the 1,754 tokens its
         number, share of the responses, weight and standard error in units of a solved task

Old words in the code: pay = reward, mark = success."""

import os
import sys
from pathlib import Path

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
import numpy as np
import torch

torch.set_num_threads(1)
torch.set_grad_enabled(False)
WORK = Path(os.environ.get("WORK", "work"))
OUT = WORK / "distance"
V, WIDTH = 151936, 2048
CHECKPOINTS, PARTS = (10, 60, 110, 160, 200), ((10, 60), (60, 110), (110, 160), (160, 200))
PAIRS = PARTS[:3] + ((10, 110), (110, 200), (10, 200))


class Step:
    """one logged step: responses with prompt g, success r, own tokens L; entries (response a, token w, d = sum of 1 - p)"""

    def __init__(self, k):
        with np.load(WORK / f"logs/own_1_{k:03d}.npz", allow_pickle=False) as z:
            self.g, self.r, self.L = z["grp"].astype(int), (z["score"] > 0.5).astype(float), z["nown"].astype(float)
            self.a, self.w, self.d = z["a"].astype(int), z["w"].astype(int), z["d"].astype(np.float32)
        self.k, self.on, self.N, self.G = k, self.L > 0, len(self.g), self.g.max() + 1
        self.n = np.bincount(self.g, minlength=self.G)

    def mean(self, x, w=None):
        """mean over the responses to the prompt, for every response; x [N] or [N, m]"""
        one = x.ndim == 1
        x = x[:, None] if one else x
        w = np.ones(self.N) if w is None else w
        q = torch.from_numpy(self.g)
        t = torch.zeros(self.G, x.shape[1], dtype=torch.float64).index_add_(0, q, torch.from_numpy(np.asarray(x * w[:, None], float)))
        weight = torch.from_numpy(np.maximum(np.bincount(self.g, w, minlength=self.G), 1e-9))[:, None]
        o = (t / weight)[q].numpy()
        return o[:, 0] if one else o

    def pay(self, x, power, kappa):
        """score x -> advantage: minus the mean of all responses to the prompt; only responses with own tokens are trained; kappa of
        the prompt's length-weighted mean is taken off (it stands for the tokens that were expected and not written)"""
        A = x - self.mean(x)
        on = self.on if x.ndim == 1 else self.on[:, None]
        A = A * on
        return A - kappa * self.mean(A, self.on * np.maximum(self.L, 1) ** (1 - power)) * on if kappa else A

    def push(self, A, at, rows, power):
        """sum over responses of advantage x dose for every kept row [rows, m]; doses divided by (length / 5000)^power"""
        i = at[self.w]
        k = i >= 0
        f = (np.maximum(self.L, 1) / 5000.0) ** (-power)
        place = torch.from_numpy(np.stack([i[k], self.a[k]]))
        S = torch.sparse_coo_tensor(place, torch.from_numpy((self.d[k] * f[self.a[k]]).astype(np.float32)), (rows, self.N))
        return torch.sparse.mm(S, torch.from_numpy(np.asarray(A, np.float32)))


def steps(a, b):
    """steps a + 1 to b; the log of step 50 is missing"""
    return [k for k in range(a + 1, b + 1) if k != 50]


def log():
    count, Q = np.zeros(V, int), np.zeros((5, V))
    for k in steps(0, 200):
        s = Step(k)
        count += np.bincount(s.w, minlength=V)
        key = s.g[s.a] * V + s.w
        u, c = np.unique(key, return_counts=True)
        m, w = c / s.n[u // V], u % V  # share of the prompt's responses that hold the token
        solved = np.bincount(s.g, s.r) / s.n
        hit = np.bincount(np.searchsorted(u, key), s.r[s.a], minlength=len(u)) / s.n[u // V]
        if k > 10:
            Q[0] += np.bincount(w, c, minlength=V)
            Q[1] += np.bincount(w, s.n[u // V] * m * (1 - m), minlength=V)
            Q[2] += np.bincount(w, s.n[u // V] * (hit - m * solved[u // V]), minlength=V)
            Q[3] += (s.n * solved * (1 - solved)).sum()
            Q[4] += s.N
    rows = np.flatnonzero(count >= 5)
    at = np.full(V, -1)
    at[rows] = np.arange(len(rows))
    share, inside, cor = Q[0] / Q[4], Q[1] / Q[4], Q[2] / np.sqrt(np.maximum(Q[1] * Q[3], 1e-9))
    cand = np.flatnonzero((share > 0.03) & (share < 0.7) & (np.abs(cor) < 0.3) & (inside > 0.01))
    R = len(rows)
    SQ, X, E2 = np.zeros((2, R)), np.zeros((4, 6, R), np.float32), np.zeros((4, 2, R))
    RT, WR, LEN = np.zeros((4, 2, R)), np.zeros((4, R), int), np.zeros((4, 2, R), np.float32)
    for k in steps(0, 200):
        s = Step(k)
        i = at[s.w]
        ok = i >= 0
        for p in (0, 1):
            d = s.d * ((np.maximum(s.L, 1) / 5000.0) ** (-p))[s.a]
            SQ[p] += np.bincount(i[ok], d[ok] ** 2, minlength=R)
            for g in [j for j, (a, b) in enumerate(PARTS) if a < k <= b]:
                A = np.stack([s.pay(s.r, p, q) for q in (0.0, 0.5, 1.0)], 1)
                length = np.log(np.maximum(s.L, 1))
                length = np.where(s.on, length, s.mean(length, s.on + 1e-9))
                X[g, 3 * p : 3 * p + 3] += s.push(A, at, R, p).numpy().T
                LEN[g, p] += s.push(s.pay(length, p, 0.5)[:, None], at, R, p).numpy()[:, 0]
                E2[g, p] += np.bincount(i[ok], d[ok] ** 2 * A[s.a[ok], 1] ** 2, minlength=R)
                RT[g, p] += np.bincount(i[ok], d[ok], minlength=R)
                if p == 0:
                    WR[g] += np.bincount(i[ok], minlength=R)
    whole = dict(rows=rows, sq=SQ / 199, X=X, E2=E2, rate=RT, writers=WR, length=LEN)
    np.savez(OUT / "log30.npz", cand=cand, share=share[cand], cor=cor[cand], inside=inside[cand], **whole)


def bf16(x):
    return torch.from_numpy((np.asarray(x).astype(np.uint32) << 16).view(np.float32).copy())


def spacing(x):
    """distance between neighbouring 16-bit numbers at the size of x"""
    return torch.exp2(((torch.from_numpy(x.astype(np.int32)) >> 7) & 255).float() - 134)


def output_matrix(step, rows):
    """the kept rows of the output matrix of one public checkpoint, as 16-bit patterns"""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "full_weights"))
    from net2 import Table

    table, out, block = Table(f"ftajwar/step_{step}_uniagent", "lm_head.weight"), np.zeros((len(rows), WIDTH), np.uint16), 9496
    for a in range(0, V, block):
        b = min(a + block, V)
        z = (rows >= a) & (rows < b)
        out[z] = table.rows(a, b)[rows[z] - a]
    return out


def weights():
    """A number counts with 1 / (rounding error^2 + usual change^2). The direction for one half of the rows comes from the other."""
    T = np.load(OUT / "log30.npz")
    rows, X = T["rows"], T["X"]
    R, B = len(rows), 2048
    W = {k: output_matrix(k, rows) for k in CHECKPOINTS}
    half = np.random.default_rng(0).permutation(R) % 2
    out = dict(half=half)
    for a, b in PAIRS:
        parts = [j for j, q in enumerate(PARTS) if a <= q[0] and q[1] <= b]
        x = X[parts, 4].sum(0) / (np.sqrt(T["sq"][1]) + 0.03)
        x = np.clip(x, *np.quantile(x, [0.001, 0.999]))
        use = T["writers"][parts].sum(0) > 0
        N, M, U = torch.zeros(2, WIDTH), torch.zeros(2, WIDTH), np.zeros(R)
        for i in range(0, R, B):  # usual change of a row, from its finest numbers
            D = bf16(W[b][i : i + B]) - bf16(W[a][i : i + B])
            fine = (spacing(W[a][i : i + B]) <= 2.0**-17).float()
            U[i : i + B] = torch.sqrt((D**2 * fine).sum(1) / fine.sum(1).clamp(min=1)).numpy()
        U = np.maximum(U, 0.25 * np.median(U[use]))
        for second in (False, True):
            if second:
                dirs = [N[1 - h] / M[1 - h].clamp(min=1e-20) for h in (0, 1)]
                dirs = [d / d.norm() * WIDTH**0.5 for d in dirs]
                y, sd = np.zeros(R), np.zeros(R)
            for i in range(0, R, B):
                D = bf16(W[b][i : i + B]) - bf16(W[a][i : i + B])
                w = 1 / (spacing(W[a][i : i + B]) ** 2 / 6 + torch.from_numpy(U[i : i + B]).float()[:, None] ** 2)
                xx = torch.from_numpy((x[i : i + B] * use[i : i + B]).astype(np.float32))[:, None]
                for h in (0, 1):
                    k = torch.from_numpy(half[i : i + B] == h)
                    if not second:
                        N[h] += (xx * w * D)[k].sum(0)
                        M[h] += (xx**2 * w)[k].sum(0)
                    else:
                        den = w[k] @ dirs[h] ** 2
                        y[i : i + B][k.numpy()] = ((w * D)[k] @ dirs[h] / den).numpy()
                        sd[i : i + B][k.numpy()] = (den**-0.5).numpy()
        out[f"y_{a}_{b}"], out[f"sd_{a}_{b}"] = y * 1e6, sd * 1e6
    np.savez(OUT / "rows30.npz", **out)


def wls(X, y, w):
    """weighted least squares"""
    d = np.sqrt((w[:, None] * X**2).sum(0))
    K = (X * w[:, None]).T @ X / d[:, None] / d
    return np.linalg.solve(K + 1e-9 * np.eye(len(K)), (X * w[:, None]).T @ y / d) / d


def fit(X, y, e2, sd, writers, rounds=8):
    """weighted least squares; the variance of a row is foretold from its reading error, the expected square of its pushes and the
    number of responses that hold the token, all learned from the residuals themselves; far rows count less"""
    parts = [np.log(sd + 1e-9), np.log(e2 + 1e-6 * e2.mean()), np.log(writers)]
    parts = [(q - q.mean()) / max(q.std(), 1e-9) for q in parts]
    crossed = [parts[0] * parts[1], parts[1] * parts[2]]
    L, w = np.stack([np.ones(len(y)), *parts, *[q * q for q in parts], *crossed], 1), np.ones(len(y))
    for _ in range(rounds):
        b = wls(X, y, w)
        r = y - X @ b
        h = np.linalg.lstsq(L, np.log(np.maximum(r * r, 1e-6 * np.median(r * r))), rcond=None)[0]
        v = np.exp(L @ h + 1.27)
        w = np.minimum(1, 3 / np.maximum(np.abs(r) / np.sqrt(v), 1e-9)) / v
    return b, w / np.mean(w * (y - X @ b) ** 2)


def read(a, b, at_once=300):
    T, Y = np.load(OUT / "log30.npz"), np.load(OUT / "rows30.npz")
    rows, cand, parts = T["rows"], T["cand"], [j for j, q in enumerate(PARTS) if a <= q[0] and q[1] <= b]
    writers, at = T["writers"][parts].sum(0), np.full(V, -1)
    at[rows] = np.arange(len(rows))
    use = np.flatnonzero(writers >= 2)
    y, sd = Y[f"y_{a}_{b}"][use], Y[f"sd_{a}_{b}"][use]
    y, sd = y / np.median(np.abs(y)), sd / np.median(sd)

    def base(p, k, floor):
        """pushes of the logged reward, common columns, expected squares; p: divide by the length; k: twice kappa"""
        n = (np.sqrt(T["sq"][p]) + floor)[use]
        columns = [np.ones(len(use)), 1 / n, T["rate"][parts, p].sum(0)[use] / n, T["length"][parts, p].sum(0)[use] / n]
        return n, T["X"][parts, 3 * p + k].sum(0)[use] / n, np.stack(columns, 1), T["E2"][parts, p].sum(0)[use] / n**2

    def explained(p, k, floor):
        _, x, N, e2 = base(p, k, floor)
        X = np.c_[x, N]
        w = fit(X, y, e2, sd, writers[use])[1]
        return 1 - (w * (y - X @ wls(X, y, w)) ** 2).sum() / (w * (y - N @ wls(N, y, w)) ** 2).sum()

    options = [(p, k, floor) for p in (0, 1) for k in (0, 1, 2) for floor in (0.01, 0.03, 0.1, 0.3)]
    p, k, floor = max(options, key=lambda o: explained(*o))  # the setting under which the logged reward explains most
    n, x, N, e2 = base(p, k, floor)
    Z = np.c_[x, N]
    beta, w = fit(Z, y, e2, sd, writers[use])
    unit, r = beta[0], y - Z @ beta
    error = 1 / np.sqrt((w * (x - N @ wls(N, x, w)) ** 2).sum())
    where = np.full(V, -1)
    where[cand] = np.arange(len(cand))
    wt, Zt, chosen = torch.from_numpy(w).float(), torch.from_numpy(Z), torch.from_numpy(use)
    M = (Zt * torch.from_numpy(w)[:, None]).T @ Zt
    d = M.diagonal().sqrt()
    Mi, rt = torch.linalg.inv(M / d[:, None] / d) / d[:, None] / d, torch.from_numpy(r * w).float()
    c, se = np.zeros(len(cand)), np.zeros(len(cand))
    for lo in range(0, len(cand), at_once):  # each token by itself beside the logged reward
        few = slice(lo, min(lo + at_once, len(cand)))
        X = torch.zeros(len(use), few.stop - lo)
        for s in map(Step, steps(a, b)):
            P, i = np.zeros((s.N, few.stop - lo), np.float32), where[s.w] - lo
            ok = (i >= 0) & (i < few.stop - lo) & (where[s.w] >= 0)
            P[s.a[ok], i[ok]] = 1  # a reward of 1 for holding the token
            X += s.push(s.pay(P, p, k / 2), at, len(rows), p)[chosen]
        X *= torch.from_numpy(1 / n).float()[:, None]
        X -= (Zt @ (Mi @ ((Zt * torch.from_numpy(w)[:, None]).T.float() @ X).double())).float()
        q = (X**2 * wt[:, None]).sum(0).double()
        c[few], se[few] = ((X.T @ rt).double() / q / unit).numpy(), (1 / torch.sqrt(q) / unit).numpy()
    z = c / se
    print(f"steps {a} to {b}: the logged reward stands out by {unit / error:.1f} reported errors; spread of {len(z)} tokens", end=" ")
    print(f"that nobody rewarded: {z.std():.2f} reported errors, so {unit / error / z.std():.1f} real ones")
    reward = np.array([unit, error])
    np.savez_compressed(OUT / f"two_checkpoints_{a}_{b}.npz", reward=reward, token=cand, share=T["share"], weight=c, error=se)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    {"log": log, "weights": weights, "read": read}[sys.argv[1]](*map(int, sys.argv[2:]))
