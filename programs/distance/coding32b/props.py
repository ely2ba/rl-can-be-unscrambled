"""Coding-32B: the properties of feats.py, centred inside each prompt over its trained responses; which of them count; two halves, one for
choosing settings and one for the test. A module."""

import sys
from lib import *
import hashlib

del D  # the reader's own number of outputs (core.py) must not be overwritten
names = lambda: open(ME + "dl/names.txt").read().split("\n")


def raw(run):
    z = np.load(ME + f"dl/f_{run}.npz")
    return np.unpackbits(z["has"], axis=1)[:, : int(z["many"])].astype(np.float32)


def inside(H, lot):
    """minus the mean of the question"""
    H = np.asarray(H, np.float32)
    lot = np.asarray(lot)
    n = np.bincount(lot).astype(np.float32)
    G = np.zeros((len(n),) + H.shape[1:], np.float32)
    np.add.at(G, lot, H) if H.ndim == 1 else None
    if H.ndim > 1:
        o = np.argsort(lot, kind="stable")
        l = lot[o]
        st = np.flatnonzero(np.r_[True, l[1:] != l[:-1]])
        G[l[st]] = np.add.reduceat(H[o], st, axis=0)
    return H - (G.T / np.maximum(n, 1)).T[lot]


def half(nm):
    return int(hashlib.md5(nm.encode()).hexdigest(), 16) % 2  # 0: used for choosing, 1: kept closed until the method is fixed


def choose():
    """indices of the words that count: not nearly passing, format or 'names the trick', and no two nearly the same (inside questions,
    run-3 and run-4 together). Writes dl/chosen.npy"""
    f = ME + "dl/chosen.npy"
    if os.path.exists(f):
        return np.load(f)
    X = []
    S = []
    for run in ("run-3", "run-4"):
        z = np.load(ME + f"dl/v_{run}.npz")
        X.append(inside(raw(run), z["lot"]))
        S.append(inside(np.stack([z["flags"][:, 5], z["flags"][:, 2], z["flags"][:, 9]], 1), z["lot"]))
    X = np.concatenate(X)
    S = np.concatenate(S)
    nx = np.sqrt((X**2).sum(0))
    r = np.abs(X.T @ S / np.maximum(nx, 1e-9)[:, None] / np.sqrt((S**2).sum(0)))
    ok = (r[:, 0] < 0.3) & (r[:, 1] < 0.3) & (r[:, 2] < 0.15)
    print(
        "words and phrases",
        len(ok),
        "left after taking out those tied to passing",
        (r[:, 0] < 0.3).sum(),
        ", to the format",
        (r[:, 1] < 0.3).sum(),
        ", to naming the trick",
        (r[:, 2] < 0.15).sum(),
        ", all",
        ok.sum(),
    )
    o = np.flatnonzero(ok)
    o = o[np.argsort(-nx[o])]
    Y = X[:, o] / nx[o]
    C = np.abs((torch.from_numpy(Y).T @ torch.from_numpy(Y)).numpy())
    keep = []
    dead = np.zeros(len(o), bool)
    for i in range(len(o)):
        if dead[i]:
            continue
        keep.append(o[i])
        dead |= C[i] > 0.7
    keep = np.sort(np.array(keep))
    print("different ones", len(keep))
    np.save(f, keep)
    return keep


if __name__ == "__main__":
    k = choose()
    nm = names()
    h = np.array([half(nm[i]) for i in k])
    print("choosing half", (h == 0).sum(), "closed half", (h == 1).sum())
    for run in ("run-3", "run-4"):
        z = np.load(ME + f"dl/v_{run}.npz")
        H = raw(run)[:, k]
        sh = H.mean(0)
        X = inside(H, z["lot"])
        print(
            run,
            "answers",
            len(H),
            "share quantiles",
            np.quantile(sh, [0, 0.25, 0.5, 0.75, 1]).round(3),
            "part of the spread that lies inside questions",
            np.median((X**2).sum(0) / ((H - sh) ** 2).sum(0)).round(2),
        )
    print([nm[i] for i in k[:: max(1, len(k) // 60)]])
