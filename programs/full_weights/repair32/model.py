"""The equations of the blind reading. A module, used by stage1.py and final2.py.

One interval between two checkpoints gives one equation for every word: how far its row of the output matrix moved = sum over the
responses of (what is read for the response) x (its push on the word) x (what Adam has delivered of it) / (usual size of the gradient)
+ common drift + error. No reward enters.

Error^2 of a word = rounding^2 + floor^2 + (a part of its own signal)^2, with heavy tails (Student weights). These sizes are learned from
the same change, together with the usual size of a reward."""

import numpy as np
from common import V, W, answers, task_of
from sched import MAIN, blocks_of

F0 = 0.2  # floor, as a share of the usual gradient
SQ = np.load(W + "hist.npz")["sq"]
half = np.random.default_rng(1).random(V) < 0.5  # two halves of the words, drawn once
_f = np.load(W + "fate.npz")
FATE = dict(zip(_f["task"].tolist(), _f["fate"].tolist()))


class Responses:
    """used, completed responses of a list of steps; without the prompts that the input embedding proves untrained (resolve.py)"""

    def __init__(s, steps):
        Z = np.load(W + "sched.npz")
        H, who, word, push, _, _ = answers([b for t in steps if t in MAIN for b in blocks_of(t)], noview=True)
        num, done = H["num"], H["status"] == 0
        use, tk = Z["used"][num], task_of(num)
        s.T, task = np.unique(tk, return_inverse=True)
        fate = np.array([FATE.get(int(x), 0) for x in tk])
        keep = use & done & (fate != 2)
        q = keep[who]
        s.who, s.word, s.push = (np.cumsum(keep) - 1)[who[q]], word[q], push[q].astype(np.float32)
        s.n = int(keep.sum())
        s.ncut = np.bincount(task[use & ~done], minlength=len(s.T))[task][keep]  # cut-off responses to the same prompt
        s.U, s.step, s.task, s.mv_task = Z["upd"][num][keep], Z["step"][num][keep], task[keep], (fate == 1)[keep]
        s.H = {k: v[keep] for k, v in H.items()}
        s.len = np.maximum(s.H["ntrain"], 1).astype(float)


def hold(U, A, E):
    """share of the push of update U that Adam delivers in the updates A to E"""
    U = np.asarray(U)
    s = np.maximum(U, A)
    return np.where(U <= E, 0.9 ** (s - U) - 0.9 ** (E - U + 1), 0.0)


def hist(s):
    """usual size of the gradient of every row at a step (Adam's second moment: 0.999 per update, 8 updates a step)"""
    w = 0.992 ** (s - np.arange(1, s + 1))
    return np.sqrt((SQ[1 : s + 1] * w[:, None]).sum(0) / w.sum() / 8)


def span(L, save, axis):
    """the equations of the interval before a checkpoint: y (words) and z (responses x words)"""
    held = hold(L.U, 8 * max(save - 9, 0), 8 * save + 7).astype(np.float32)
    me = np.flatnonzero(held > 2e-3)
    back = np.full(L.n, -1)
    back[me] = np.arange(len(me))
    c = np.load(W + f"head_{save}.npz")
    q = back[L.who] >= 0
    who, word, p, h = back[L.who[q]], L.word[q], L.push[q], held[me]
    used = np.flatnonzero((np.bincount(word, p * h[who], V) > 0.02) & (np.arange(V) < 151643) & (c["size"] > 0))
    col = np.full(V, -1)
    col[used] = np.arange(len(used))
    k = col[word] >= 0
    x = np.zeros((len(me), len(used)), np.float32)
    x[who[k], col[word[k]]] = p[k]
    us = hist(save)[used]
    med = float(np.median(us))
    damp = (1 / np.sqrt((us / med) ** 2 + F0**2) / med).astype(np.float32)
    rnd = c["size"][used].astype(np.float64) / 5120**0.5  # rounding error of a row
    y = (c["y"][used] @ axis).astype(np.float64)
    ys = float(np.median(rnd))
    x *= h[:, None] * damp[None]
    com, s2 = x.sum(0), np.sqrt((x**2).sum(0))
    N = np.stack([np.ones(len(used)), damp / np.median(damp), com / np.median(np.abs(com))])  # common drift, fitted freely
    return dict(me=me, z=x, y=y / ys, rnd=rnd / ys, N=N, used=used, s2=s2, save=save)


def fit(S, words=None, rounds=4, start=(9.0, 0.3), tau=1.0, nu=4.0):
    """readings b ~ N(0, tau^2) -> b, information matrix A and right side B (in units where the error is 1), and the sizes that
    were learned; words: only these equations"""
    r = slice(None) if words is None else np.flatnonzero(words[S["used"]])
    z, y, N, rnd, s2 = S["z"][:, r], S["y"][r], S["N"][:, r], S["rnd"][r], S["s2"][r]
    fl2, pr2 = start
    w = np.ones(len(y))
    for _ in range(rounds):
        sig2 = rnd**2 + fl2 + pr2 * tau**2 * s2**2
        sg = np.sqrt(w / sig2)
        zz = z * sg.astype(np.float32)
        t = y * sg
        Q, _ = np.linalg.qr((N * sg).T)
        t = t - Q @ (Q.T @ t)
        zq = zz @ Q.astype(np.float32)
        A = (zz @ zz.T - zq @ zq.T).astype(np.float64)
        B = (zz @ t.astype(np.float32) - zq @ (Q.T @ t).astype(np.float32)).astype(np.float64)
        low = np.linalg.cholesky(A + np.eye(len(A)) / tau**2)
        b = np.linalg.solve(low.T, np.linalg.solve(low, B))
        var = (np.linalg.inv(low) ** 2).sum(0)  # diagonal of the inverse
        tau = float(np.sqrt((b**2 + var).mean()))
        co = np.linalg.lstsq((N * sg).T, y * sg - b.astype(np.float32) @ zz, rcond=None)[0]
        e = y - b.astype(np.float32) @ z - co @ N
        e2 = e**2 + np.einsum("i,ij,ij->j", var.astype(np.float32), z, z)  # what the uncertainty of the readings adds
        w = (nu + 1) / (nu + e2 / sig2)
        X = np.stack([np.ones(len(y)), tau**2 * s2**2]).T
        ww = w / sig2**2
        q = np.linalg.solve((X * ww[:, None]).T @ X, (X * ww[:, None]).T @ (w * e2 - rnd**2))
        fl2, pr2 = float(np.clip(q[0], 0.05, None)), float(np.clip(q[1], 0.0, 5.0))
    return dict(b=b, A=A, B=B, tau=tau, start=(fl2, pr2), co=co, w=w, var=var, r=r)
