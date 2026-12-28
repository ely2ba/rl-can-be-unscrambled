"""The reading of every drawn response of steps 1 to 43 (89.7% and 85.7% of the pairs in Table 14).

    python single.py v7        python single.py v8

reads   WORK/judged/out/ (vectors.py, words.py, main_pass.py), WORK/judged/out/exam/<run>_1-43_k1_o0.json (exam_far.py: how fast
        the direction changes in the course of the run)
writes  WORK/judged/judged_<run>.npz, one row per drawn response"""

import json
import re
import sys

from exam_far import *

if __name__ == "__main__":
    run = sys.argv[1]
    p = Fast(run)
    a = p.a
    score = a.claimed
    z = np.load(f"{HOME}/out/far/{run}_1-43_k1_o0.npz")
    found = json.load(open(f"{HOME}/out/exam/{run}_1-43_k1_o0.json"))
    n0 = len(p.id)
    x = np.load(f"{HOME}/out/far/gram_{run}.npy")
    G0 = np.zeros((3 * n0, 3 * n0), np.float32)
    G0[np.triu_indices(3 * n0)] = x
    G0 = G0 + G0.T - np.diag(np.diag(G0))
    # the zero line: 200 times the scores dealt anew inside the prompts. The random numbers are drawn in the order of exam_far.py, so that both programs use the same deals
    dice = np.random.default_rng(7)
    groups = [np.flatnonzero(a.group == g) for g in np.unique(a.group)]
    order = np.concatenate(groups)
    for _ in range(500):
        [dice.permutation(i) for i in groups]
    w = np.load(f"{HOME}/out/words_{run}.npz")
    f = np.unpackbits(w["f"], axis=0)[: int(w["n"])]
    flag = a.flag
    early = a.round <= 43
    g = np.unique(a.group[early], return_inverse=True)[1]
    c = np.bincount(g)
    inside = lambda x: x - (np.stack([np.bincount(g, x[:, j]) for j in range(x.shape[1])], 1) / c[:, None])[g]
    fi, xi = inside(flag[early][:, None])[:, 0], inside(f[early].astype(float))
    var, vf = (xi**2).mean(0), (fi**2).mean()
    cor = (fi @ xi) / np.sqrt((fi**2).sum() * np.maximum((xi**2).sum(0), 1e-9))
    dice.permutation(np.flatnonzero((var > 0.6 * vf) & (np.abs(cor) < 0.2) & np.array([not SAME.search(s) for s in w["names"]])))
    del xi, f
    put = lambda v, q: (lambda y: (y.__setitem__(order, v[q]), y)[1])(np.zeros(len(v)))
    X0, _, NN = p.line(score, flag[:, None], ROUNDS)
    deal = p(np.stack([put(score, np.concatenate([dice.permutation(i) for i in groups])) for _ in range(200)], 1), ROUNDS)
    W0 = NN.sum(1)
    idx, s = z["answers"], z["stretch"]
    n, kinds = len(idx), len(z["kinds"])
    e = z["sign"] / z["rms"][s]
    rd, q = p.round[idx], a.group[p.id][idx]
    same, other, apart = s[:, None] == s[None], q[:, None] != q[None], np.abs(rd[:, None] - rd[None])
    x0 = X0[idx] * e
    W = deal[idx] * e[:, None]
    N = NN[idx] * e[:, None]
    N = N[:, np.abs(N).sum(0) > 0]
    w0 = W0[idx] * np.abs(e)
    pos = np.concatenate([idx + j * n0 for j in range(kinds)])
    G = G0[np.ix_(pos, pos)].astype(float) * np.tile(same, (kinds, kinds))
    at = [np.arange(j * n, (j + 1) * n) for j in range(kinds)]
    B = {}
    k = G[np.ix_(at[0], at[0])]
    B[1] = -np.linalg.solve(k + 1e-4 * np.trace(k) / len(k) * np.eye(len(k)), G[np.ix_(at[0], at[1])]).T
    part = lambda M, i: M[:n, :n].copy() if i == 0 else freed(M, B[i], at[i], at[0])
    Ks = [part(G, i) for i in range(2)]
    T, P_ = table(z, "T"), table(z, "P")
    Rs = [(part(T, i) - part(P_, i)) * other for i in range(2)]
    del G, T, P_

    def read(K_, b):
        A = K_ @ N
        I = np.linalg.pinv(N.T @ A)
        b = b - A @ (I @ (N.T @ b))
        k = K_ - A @ I @ A.T
        kx = k @ x0
        h = x0 @ kx
        th = (x0 @ b) / h
        ev, u = np.linalg.eigh(k)
        ok = ev > 1e-6 * ev[-1]
        y = (u.T @ (b - th * kx))[ok] / np.sqrt(ev[ok])
        nu = np.sqrt((y**2).sum() / (ok.sum() - 1))
        return dict(k=k, b=b / nu, th=th / nu)

    parts = []
    for i, reach in zip((0, 1), found["reach"]):
        C = np.exp(-apart / reach)
        K_, r = Ks[i] * C, Rs[i] * C
        J = (W * (r @ W)).sum(0) / (W * (K_ @ W)).sum(0)
        parts.append(read(K_, r @ x0 - J.mean() * (K_ @ x0)))
    # every response gets the reward that explains the change best, with a prior of size one
    Km, bm = sum(max(d["th"], 0) ** 2 * d["k"] for d in parts), sum(max(d["th"], 0) * d["b"] for d in parts)
    w = w0 * np.sign(e)
    M = Km * w[:, None] * w[None]
    reading = np.linalg.solve(M + np.eye(n), w * bm)
    true = a.true[p.id][idx]
    i, j = np.triu_indices(n, 1)
    ok = (q[i] == q[j]) & (np.abs(true[i] - true[j]) > 1e-6)
    i, j = i[ok], j[ok]
    print(
        run, "right", int(((reading[i] > reading[j]) == (true[i] > true[j])).sum()), "of", len(i), "pairs; exam_far.py says", found["pairs"]
    )
    np.savez(
        f"{HOME}/judged_{run}.npz",
        response=p.id[idx],
        step=rd,
        prompt=a.z["prompt"][p.id][idx],
        place=a.place[p.id][idx],
        reading=reading,
        advantage=true,
        claimed=a.claimed[p.id][idx],
        reward=a.z["reward"][p.id][idx],
        length=a.length[p.id][idx],
    )
