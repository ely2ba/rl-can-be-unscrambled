"""The reading of Repair-32B that was sealed.

    WORK=<folder> python final2.py 9 19 29 ... 179

For every checkpoint: all used, completed responses of the ten steps before it, except those to prompts that were proved untrained. The
change of the output matrix in this interval and in the next one is read together (the last steps of an interval have only half
arrived in its checkpoint). Read are all words; two halves of the words, which can be held against each other; and the change of two far
intervals, which knows nothing of these responses. No reward enters.

Reads  WORK/repair32/blk/, sched.npz, fate.npz, hist.npz, head_*.npz, stage2.npz
Writes WORK/repair32/pay_<checkpoint>.npz, one entry for every response of the ten steps:
    num, task, step, U     running number, number of the prompt, step, update (8 x step + place)
    ncut, sure, len        cut-off responses to the same prompt, prompt was proved trained, tokens with loss
    raw                    free reading: any number, 0 = nothing trained
    ps, pay                chance of a success; expected value of reward minus mean (times 2.1), if cut-off responses count as failures
    own_ps, own_pay, own_cutright      the same if cut-off responses may have succeeded; expected number of successes among them
    sp_ps, sp_pay          the same if the trainer divides by the standard deviation of the prompt
    free_alike, free_ps    without the knowledge of `sure`: chance that all eight scored the same; chance of a success
    h1_, h2_, far0_, far1_ the same from half the words, and from the change before the checkpoints `far0`, `far1`
and SZ, SP, rules: how well five rules foretell the other half of the words (the rule with cut-off responses as failures did best).
Two to four minutes and up to 3.5 GB of memory for a checkpoint."""

import gc
import sys
import time

import numpy as np
from common import SAVES, W
from decode2 import decode2, hyps
from model import Responses, fit, half, span

ST = np.load(W + "stage2.npz")
PHI = 3.0
RULES = (
    ("cut=0", 2.1, 1),
    ("own result", 2.1, 1),
    ("divided by spread", 0.9, 1),
    ("cut left out", 2.2, 1),
    ("cut=0", 2.1, -1),
    ("own result", 2.1, -1),
)


def mix(s):
    """best mix of the 24 directions for an interval (stage2.py)"""
    a = np.linalg.solve(ST[f"C{s}"], ST[f"m{s}"])
    return a / np.linalg.norm(a)


def joined(L, spans, words, rounds, starts=None):
    """information of all intervals added, in units where a usual reward is 1 -> A, B, free readings, learned sizes"""
    A, B, info = np.zeros((L.n, L.n), np.float32), np.zeros(L.n), []
    for j, S in enumerate(spans):
        tau, start = (0.85, (1.0, 0.45)) if starts is None else starts[j]
        F = fit(S, words, rounds=rounds, start=start, tau=tau)
        A[np.ix_(S["me"], S["me"])] += (F["A"] * F["tau"] ** 2).astype(np.float32)
        B[S["me"]] += F["B"] * F["tau"]
        info.append((F["tau"], F["start"]))
    M = A.copy()
    M[np.arange(L.n), np.arange(L.n)] += 1
    b = np.linalg.solve(M, B.astype(np.float32)).astype(float)
    del M
    gc.collect()
    return A, B, b, info


def cross2(L, mem, now, H, rule, c, sign, sizes=None):
    """patterns weighed on one half of the words, judged on the other: log of the mean likelihood of a prompt.
    sizes: for each number of successes the size of the reward that the other half shows for the pattern of the first"""
    tot = n = 0
    for (A1, B1, b1), (A2, B2, _) in (H, H[::-1]):
        d = decode2(L.task, L.ncut, A1, sign * B1, sign * b1, rule, c, PHI, sure=L.mv_task, sweeps=4)
        e, q = d["pay"], d["q"]
        Ab1, Ab2 = (A1 @ e.astype(np.float32)).astype(float), (A2 @ e.astype(np.float32)).astype(float)
        for m in mem:
            if not now[m[0]]:
                continue
            nu = int(L.ncut[m[0]])
            X, K, J, lp, _, bn, cb, zero = hyps(len(m), nu, rule)
            pr = d["lk"][len(m)][K] + lp
            a1, a2 = A1[np.ix_(m, m)], A2[np.ix_(m, m)]
            g1, g2 = sign * B1[m] - Ab1[m] + a1 @ e[m], sign * B2[m] - Ab2[m] + a2 @ e[m]
            q1, q2 = (0.5 * np.einsum("ij,jk,ik->i", X * c, a, X * c) for a in (a1, a2))
            if rule == "own result":
                pr = pr + cb + J * np.log(q[bn]) + (nu - J) * np.log(1 - q[bn])
            w = ((X @ g1) * c - q1) / PHI + pr
            if L.mv_task[m[0]]:
                w = np.where(zero, -1e9, w)
            w = w - w.max()
            w -= np.log(np.exp(w).sum())
            z = w + ((X @ g2) * c - q2) / PHI
            tot += z.max() + np.log(np.exp(z - z.max()).sum())
            n += 1
            if sizes is not None:
                p = np.exp(w)
                np.add.at(sizes[0], K, p * (X @ g2))
                np.add.at(sizes[1], K, p * 2 * q2 / c**2)
    return tot / n


if __name__ == "__main__":
    for s in map(int, sys.argv[1:]):
        t0, two = time.time(), s < 179
        L = Responses(range(max(s - 12, 1), s + (11 if two else 1)))
        now = (L.step <= s) & (L.step >= max(s - 9, 1))
        spans = [span(L, k, mix(k)) for k in ((s, s + 10) if two else (s,))]
        A, B, b, info = joined(L, spans, None, 3)
        H = [joined(L, spans, words, 2, info)[:3] for words in (half, ~half)]
        ti = np.unique(L.task, return_inverse=True)[1]
        mem = [np.flatnonzero(ti == i) for i in range(ti.max() + 1)]
        print(f"checkpoint {s}: {L.n} responses, {int(now.sum())} of these ten steps, {time.time() - t0:.0f} s", flush=True)
        g, sizes = {}, {("cut=0", 1): np.zeros((2, 9)), ("divided by spread", 1): np.zeros((2, 9))}
        for r, c, sg in RULES:
            d = decode2(L.task, L.ncut, A, sg * B, sg * b, r, c, PHI, sweeps=5)
            g[f"{r}, sign {sg}"] = (
                round(cross2(L, mem, now, H, r, c, sg, sizes.get((r, sg))), 4),
                round(d["bound"], 1),
                d["q"].round(2).tolist(),
            )
        print("   rule: other half foretold per prompt, joint bound, share of successes among the cut-off ones", g, flush=True)
        SZ, SP = sizes.values()
        out = dict(num=L.H["num"][now], task=L.T[L.task][now], step=L.step[now], U=L.U[now], ncut=L.ncut[now], sure=L.mv_task[now])
        out |= dict(len=L.len[now], SZ=SZ, SP=SP)
        sets = [("", A, B, b), ("h1_", *H[0]), ("h2_", *H[1])]
        for j, far in enumerate(sorted(SAVES, key=lambda x, s=s: abs(abs(x - s) - 60))[:2]):
            c_, S = np.load(W + f"head_{far}.npz"), dict(spans[0])
            rnd = c_["size"][S["used"]].astype(float) / 5120**0.5
            ys = float(np.median(rnd))
            S.update(y=(c_["y"][S["used"]] @ mix(far)).astype(float) / ys, rnd=np.maximum(rnd / ys, 0.05))
            sets.append((f"far{j}_", *joined(L, [S], None, 2)[:3]))
            out[f"far{j}"] = far
        for nm, aa, bb, rr in sets:
            out[nm + "raw"] = rr[now]
            for tag, r, c in (("", "cut=0", 2.1), ("own_", "own result", 2.1), ("sp_", "divided by spread", 0.9)):
                d = decode2(L.task, L.ncut, aa, bb, rr, r, c, PHI, sweeps=6, sure=L.mv_task)
                out[nm + tag + "ps"], out[nm + tag + "pay"] = d["ps"][now].astype(np.float32), d["pay"][now].astype(np.float32)
                if tag == "own_":
                    out[nm + "own_cutright"] = d["cutright"][now].astype(np.float32)
                if nm == "":
                    d = decode2(L.task, L.ncut, aa, bb, rr, r, c, PHI, sweeps=6)
                    out[tag + "free_alike"], out[tag + "free_ps"] = d["alike"][now].astype(np.float32), d["ps"][now].astype(np.float32)
        np.savez_compressed(W + f"pay_{s}.npz", **out, rules=np.array([repr(g)]))
        print("   written", f"{time.time() - t0:.0f} s", flush=True)
