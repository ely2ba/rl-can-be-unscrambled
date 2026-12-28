"""Judged-49B: every round with two Adam steps is undone into two pictures (undo.py), one for each step's 8 responses.

python sharp.py v7        or v8; writes prep/sharp_<run>.npz: products of the responses' pushes with the changes"""

import sys, time
from parts2 import *
import undo

KINDS = ["all", "thinking", "named", "wide", "once"] + [f"now{k}" for k in range(8)] + [f"before{k}" for k in range(8)]


def pictures(run, r, folder="changes"):
    """[(picture, step)] with unit rms; step = None if the round can't be undone"""
    z = np.load(f"{folder}/{run}_{r:03d}.npz")
    q, s = z["q"], z["scale"] / 3e-5
    if s.max() * 127 < 2.1:  # largest move of two steps; five steps reach 5
        tau, c = undo.ratio(np.bincount(np.abs(q.astype(np.int16)).ravel(), minlength=128).astype(float))
        out = list(zip(undo.split(q, s, tau), (0, 1)))
    else:
        tau, out = np.nan, [((q * s[:, None].astype(np.float32)).transpose(1, 0, 2).reshape(OUT, -1).astype(np.float32), None)]
    return [(p / np.sqrt((p**2).mean()), k) for p, k in out], tau


if __name__ == "__main__":
    run = sys.argv[1]
    folder = sys.argv[2] if len(sys.argv) > 2 else "changes"
    t0 = time.time()
    say = lambda *x: print(f"[{time.time() - t0:5.0f} s]", *x, flush=True)
    p = Parts.__new__(Parts)
    p.run, p.a = run, Answers(run)
    a = p.a
    p.rows = Rows(a)
    q = 1 - np.load(f"prep/guess_{run}.npy").astype(np.float32)
    v = p.rows.vectors(a, q)[:, 0]
    s = np.sqrt((v**2).mean(0))
    v /= s
    Q, size = main_directions(v)
    del v
    h = shrink(size, 1.0) - 1
    say("metric ready")
    f = features(p, 18)  # 1, thinking (standardized), 8 now, 8 before
    own = np.repeat(np.arange(len(a.length)), a.length)
    place = np.arange(len(own)) - np.repeat(a.start[:-1], a.length)
    think = (place < a.border[own]).astype(np.float32)
    w = np.concatenate([np.stack([q, q * think, q * a.z["talk"], q * a.z["wide"], np.ones_like(q)], 1), f[:, 2:] * q[:, None]], 1).astype(
        np.float32
    )
    del f
    which, times = {}, {}
    for r in ROUNDS:
        n = len(a.of[r])
        st = draws(n, *SETUP[n])
        which[r] = np.unique(np.concatenate(st))
        times[r] = np.stack([np.bincount(x, minlength=n)[which[r]] for x in st])  # [steps, drawn answers]: how often drawn
    glob = np.concatenate([a.of[r][which[r]] for r in ROUNDS])
    F = p.rows.vectors(a, w, which=glob) / s
    del w
    say("vectors", F.shape)
    out, at = {}, 0
    for r in ROUNDS:
        n = len(which[r])
        x = F[at : at + n].transpose(1, 0, 2).reshape(-1, OUT)
        at += n  # [kinds x answers, outputs]
        xq = x @ Q
        out[f"G_{r}"] = (x @ x.T + (xq * h) @ xq.T).astype(np.float32)
        out[f"raw_{r}"] = (x[:n] @ x[:n].T).astype(np.float32)
        pics, tau = pictures(run, r, folder)
        S = 0
        for D, k in pics:
            qd = Q.T @ D
            out[f"H_{r}_{0 if k is None else k}"] = (x @ D + (xq * h) @ qd).astype(np.float32)
            S = S + D.T @ D + (qd.T * h) @ qd
        S /= OUT
        out[f"S_{r}"] = S[np.triu_indices(RANK)].astype(np.float16)
        out[f"which_{r}"], out[f"times_{r}"], out[f"tau_{r}"] = which[r], times[r], tau
        say(r, "pictures", len(pics), "size of second gradient / first", None if np.isnan(tau) else round(tau, 2))
    np.savez(f"prep/sharp_{run}{'' if folder == 'changes' else '_' + folder}.npz", kinds=np.array(KINDS), **out)
    say("end")
