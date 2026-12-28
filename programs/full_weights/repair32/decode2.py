"""From free readings to rewards of 0 and 1. A module, used by final2.py.

Inside a prompt the reward can only be 0 or 1, and what trains is the reward minus a mean. So every pattern of rights and wrongs of a prompt
is weighed against the change of the weights. How often a prompt has 0, 1, 2 ... successes is learned on the way. No reward enters.

rule: how the mean is taken. "cut=0": over all eight, cut-off responses count as failures. "own result": over all eight, cut-off ones may
have succeeded, too (they are not trained on, but they count in the mean). "cut left out": over the completed ones. "divided by spread":
as "cut=0", and divided by the standard deviation of the prompt."""

from math import comb

import numpy as np

PAT = {n: ((np.arange(2**n)[:, None] >> np.arange(n)) & 1).astype(float) for n in range(1, 9)}
_H = {}


def hyps(nc, ncut, rule):
    """all patterns of a prompt with nc completed and ncut cut-off responses -> what trains each response (up to the factor c), number of
    successes, of successes among the cut-off ones, log of the prior inside a number, the pattern itself, class of the share of successes,
    log of the ways to choose the cut-off ones, is nothing trained?"""
    key = (nc, ncut, rule)
    if key not in _H:
        R = PAT[nc]
        k = R.sum(1).astype(int)
        X, K, Jv, P, RR = [], [], [], [], []
        for j in range(ncut + 1) if rule == "own result" else [0]:
            p = k / nc if rule == "cut left out" else (k + j) / 8
            x = R - p[:, None]
            if rule == "divided by spread":
                sd = np.sqrt(p * (1 - p))
                x = np.where(sd[:, None] > 0, x / np.maximum(sd, 1e-9)[:, None], 0.0)
            X.append(x)
            K.append(k)
            Jv.append(np.full(len(k), j))
            P.append(np.bincount(k)[k])
            RR.append(R)
        X, K, Jv, P, RR = map(np.concatenate, (X, K, Jv, P, RR))
        f = K / nc
        kind = np.where(f == 0, 0, np.where(f <= 0.5, 1, np.where(f < 1, 2, 3)))
        ways = np.array([np.log(comb(ncut, int(j))) for j in Jv])
        _H[key] = (X, K, Jv, -np.log(P), RR, kind, ways, np.abs(X).sum(1) < 1e-9)
    return _H[key]


def decode2(task, ncut, A, B, b0, rule, c, phi=1.0, sweeps=5, sure=None):
    """A, B: information matrix and right side (model.fit), b0: free readings, c: size of a reward, phi: softness.
    sure: prompts that were trained on for certain; there not all eight can have scored the same.
    -> ps = chance of a success, alike = chance that nothing was trained, pay = expected value of what trains, and more"""
    n = len(task)
    b = b0.copy()
    ids, ti = np.unique(task, return_inverse=True)
    mem = [np.flatnonzero(ti == i) for i in range(len(ids))]
    Ab = (A @ b.astype(A.dtype)).astype(float)
    ps, al, js = np.zeros(n), np.zeros(n), np.zeros(n)
    lk = {m: np.full(m + 1, -np.log(m + 1.0)) for m in range(1, 9)}
    q = np.full(4, 0.15)
    pre = [(m, *hyps(len(m), int(ncut[m[0]]), rule), A[np.ix_(m, m)]) for m in mem]
    quad = [-0.5 * np.einsum("ij,jk,ik->i", h[1] * c, h[-1], h[1] * c) for h in pre]
    for _ in range(sweeps):
        ck, cq, low = {m: np.zeros(m + 1) for m in range(1, 9)}, np.zeros((4, 2)), 0.0
        for h, qd in zip(pre, quad):
            m, X, K, J, lp, R, bn, cb, zero, Att = h
            nc, nu = len(m), int(ncut[m[0]])
            g = B[m] - Ab[m] + Att @ b[m]  # what the other prompts leave unexplained
            like = ((X @ g) * c + qd) / phi
            ll = like + lk[nc][K] + lp
            if rule == "own result" and nu:
                ll = ll + cb + J * np.log(q[bn]) + (nu - J) * np.log(1 - q[bn])
            if sure is not None and sure[m[0]]:
                ll = np.where(zero, -1e9, ll)
            w = np.exp(ll - ll.max())
            w /= w.sum()
            new = c * (w @ X)
            low += (w * (ll - like - np.log(np.maximum(w, 1e-300)))).sum() + float(w @ qd) / phi + 0.5 * float(new @ Att @ new) / phi
            d = new - b[m]
            ps[m], al[m], js[m] = w @ R, w[zero].sum(), w @ J
            if np.abs(d).max() > 1e-5:
                Ab += A[:, m] @ d
                b[m] = new
            np.add.at(ck[nc], K, w)
            if nu:
                np.add.at(cq[:, 0], bn, w * J)
                np.add.at(cq[:, 1], bn, w * nu)
        lk = {m: np.log((v + 0.5) / (v.sum() + 0.5 * len(v))) for m, v in ck.items()}
        q = np.clip((cq[:, 0] + 0.5) / (cq[:, 1] + 1.0), 0.002, 0.95)
    return dict(lk=lk, ps=ps, alike=al, cutright=js, pay=b, bound=float(B @ b - 0.5 * b @ Ab) / phi + low, q=q)
