"""Turns pushes and changes of one run into the directions of its own texts.

Scale of each of the 5,120 outputs: root of the second moment of single trained tokens' rows (advantage x (1 - p) x (row - expected row)),
because Adam divides by it. Directions: eigenvectors of the same second moment (all trained tokens of the run). No weight is used.

    python rot.py run-3 45 156; python rot.py run-4 45 115
reads   log/, weights/, dl/v_<run>.npz
writes  dl/r_<run>.npz: e (eigenvalues, mean 1, largest first), think, rest (responses x 5120, float16, times unit), tie (steps x
5120), unit
        dl/d_<run>.npy: changes from checkpoint s to s + 1 (steps x 5120 x 192, float16, times du[s]), dl/du_<run>.npz"""

import sys
from lib import *
import time

run, a0, b0 = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
MATS = np.arange(14, 20)
T0 = time.time()
z = np.load(ME + f"dl/v_{run}.npz")
mu = z["mu"]
step = z["step"]
steps = np.arange(a0, b0 + 1)


def words(s):
    """trained words of step s (word x 2 + part), square sum of a (1-p), tie weight -.02 (log p - log p of the start model) (1-p)"""
    l = log(run, s)
    n = l["n"]
    i = np.repeat(np.arange(len(n)), n)
    m = l["mask"] > 0
    w = (1 - np.exp(l["lp"].astype(np.float64))) * m
    th, _ = thinking(l["tok"], n)
    q = np.flatnonzero(m)
    tok, at = np.unique(l["tok"][q].astype(np.int64) * 2 + (~th[q]), return_inverse=True)
    wa = w[q] * l["adv"][i[q]]
    tie = np.bincount(at, -0.02 * (l["lp"][q].astype(np.float64) - l["ref"][q].astype(np.float64)) * w[q], len(tok))
    return tok, np.bincount(at, wa**2, len(tok)), tie


if __name__ == "__main__":
    f = ME + f"dl/U_{run}.npz"
    if not os.path.exists(f):
        W2 = np.zeros(2 * 100278)
        k = 0
        TIE = {}
        for x in steps:
            if not (step == x).any():
                continue
            q2, w2, tie = words(int(x))
            r = head(q2 // 2) - mu[q2 % 2]
            TIE[int(x)] = tie.astype(np.float32) @ r
            if w2.sum() > 0:
                W2[q2] += w2 / w2.sum()
                k += 1  # every step the same weight
        q2 = np.flatnonzero(W2 > 0)
        C = torch.zeros(D, D)
        print(run, "different words", len(q2), round(time.time() - T0), "s", flush=True)
        for j in range(0, len(q2), 4096):
            t = q2[j : j + 4096]
            x = torch.from_numpy((head(t // 2) - mu[t % 2]) * np.sqrt(W2[t]).astype(np.float32)[:, None])
            C += x.T @ x
        C /= k
        sd = np.sqrt(np.maximum(C.diagonal().numpy(), 1e-20))
        sd = sd / np.median(sd)
        C = C / torch.from_numpy(np.outer(sd, sd))
        C = C / (C.trace() / D)
        print(
            run,
            "second moment of words",
            k,
            "steps",
            round(time.time() - T0),
            "s; scale of outputs, quantiles",
            np.quantile(sd, [0, 0.01, 0.5, 0.99, 1]).round(2),
            flush=True,
        )
        e, U = torch.linalg.eigh(C)
        e = e.flip(0).numpy()
        U = U.flip(1).contiguous()
        print("directions", round(time.time() - T0), "s", flush=True)
        np.savez(f, e=e, U=U.numpy(), sd=sd, tie=np.array([TIE.get(int(s), np.zeros(D, np.float32)) for s in steps]))
        del C
    g = np.load(f)
    U = torch.from_numpy(g["U"])
    sd = g["sd"]
    e = g["e"]
    out = {}
    for k in ("think", "rest"):
        out[k] = (torch.from_numpy(z[k].astype(np.float32) / sd) @ U).numpy()
    m = np.maximum(np.abs(out["think"]).max(1), np.abs(out["rest"]).max(1)) / 1000
    np.savez(
        ME + f"dl/r_{run}.npz",
        e=e,
        think=(out["think"] / m[:, None]).astype(np.float16),
        rest=(out["rest"] / m[:, None]).astype(np.float16),
        unit=z["unit"] * m,
        tie=(torch.from_numpy(g["tie"] / sd) @ U).numpy(),
        steps=steps,
    )
    del out
    print("pushes turned", round(time.time() - T0), "s", flush=True)
    steps = steps[steps >= START[run]]
    dd = np.lib.format.open_memmap(ME + f"dl/d_{run}.npy", "w+", np.float16, (len(steps), D, 192))
    du = np.zeros(len(steps))
    old = save(run, int(steps[0]), MATS)
    size = []
    for k, s in enumerate(steps):
        new = save(run, int(s) + 1, MATS)
        x = (U.T @ torch.from_numpy((new - old).transpose(1, 0, 2).reshape(D, -1).copy())).numpy()
        size.append(np.sqrt((new**2).mean()))
        old = new
        du[k] = np.abs(x).max() / 1000 + 1e-30
        dd[k] = (x / du[k]).astype(np.float16)
        if k % 20 == 0:
            print(run, int(s), round(time.time() - T0), "s", flush=True)
    dd.flush()
    np.savez(ME + f"dl/du_{run}.npz", du=du, steps=steps, size=np.array(size))
    os.remove(f)
    print("done", round(time.time() - T0), "s", flush=True)
