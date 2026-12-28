"""G2: the 30B run through the reader of full.py: the same equations (function solve), with what the correct log alone would have given.
Trainer's rule of this run as printed (reviews/full_final.md): mark minus mean, divided by the spread, nothing where all 8 are alike; a response's push is divided by its length.
-> s30/<a>.npz: rows (number of the response in whole_reads.npz), read (check), m (with division by the length), m0 (without), columns and S as 8-bit numbers.      python s30.py a [a ...]"""
import sys; sys.path.insert(0, "/tmp/claude-0/s/625040582971/scratchpad/plan58/environments")
from lib import *
import gc
sys.path.insert(1, PAY); from full import hold, V, FLOOR, HALF
from pathlib import Path
F = Path(S + "plan39/whole"); BLOCK = 4096
def system(a, run="mean"):
    spans = [(a, a + 10)] + [(a + 10, a + 20)] * (F / f"change {run} {a + 20}.npz").exists(); logs = {s: dict(np.load(f)) for s in range(max(1, a - 4), spans[-1][1] + 1) if (f := F / f"log {run} {s}.npz").exists()}
    n = sum(len(z["own"]) for z in logs.values()); used = np.unique(np.concatenate([z["word"] for z in logs.values()])); col = np.full(V, -1); col[used] = np.arange(len(used)); out = {k: np.concatenate([z[k] for z in logs.values()]) for k in ("group", "score", "right", "own")}; out["step"] = np.repeat(list(logs), [len(z["own"]) for z in logs.values()]); out["group"] = out["group"] + 1000 * out["step"]
    who, cc, val, at = [], [], [], 0
    for z in logs.values(): who.append(z["answer"].astype(np.int64) + at); cc.append(col[z["word"]]); val.append(z["push"].astype(np.float32)); at += len(z["own"])
    who, cc, val = np.concatenate(who), np.concatenate(cc), np.concatenate(val); o = np.argsort(cc, kind="stable"); who, cc, val = who[o], cc[o], val[o]; N = len(used); edge = np.searchsorted(cc, np.arange(0, N + BLOCK, BLOCK).clip(max=N))
    usual = np.sqrt(np.bincount(cc, val.astype(float) ** 2, N) / len(logs)); damp = 1 / (usual / np.median(usual) + FLOOR); K, B = np.zeros((n + 3, n + 3), np.float32), np.zeros(n + 3)
    for p, q in spans:
        c = np.load(F / f"change {run} {q}.npz"); y, size = c["y"][used].astype(float), c["size"][used].astype(float); rounding = np.maximum(size, 1e-12) / 2048 ** .5; held = np.array([hold(s, p, q) for s in out["step"]]); v = val * held[who]
        common = np.stack([np.bincount(cc, v, N), *(sum(hold(s, p, q) * log_[f"all{e}"][used].astype(float) for s, log_ in logs.items()) for e in (0, 8))]) * damp; s_ = np.sqrt(np.bincount(cc, (v * damp[cc]) ** 2, N)); big = (size > 0) & (s_ > np.median(s_[size > 0]))
        unit = HALF * float(np.sqrt(np.median(np.maximum(y ** 2 - rounding ** 2, 0)[big]) / np.median(s_[big] ** 2))); error = np.sqrt(rounding ** 2 + unit ** 2 * (s_ ** 2 + (common ** 2).sum(0) / n)); f = np.where(size > 0, unit / error, 0); w = np.where(size > 0, y / error, 0)
        for i, (i0, i1) in enumerate(zip(edge, edge[1:])):
            c0 = i * BLOCK; k = min(BLOCK, N - c0); x = np.zeros((n + 3, k), np.float32); np.add.at(x, (who[i0:i1], cc[i0:i1] - c0), (v[i0:i1] * damp[cc[i0:i1]]).astype(np.float32)); x[n:] = 10 * common[:, c0:c0 + k]; x *= f[c0:c0 + k].astype(np.float32); K += x @ x.T; B += x @ w[c0:c0 + k].astype(np.float32)
    return out, n, K, B
if __name__ == "__main__":
    os.makedirs(E + "s30", exist_ok=True); R = np.load(S + "plan39/whole_reads.npz"); where, read = R["where"], R["read"]; first = {}
    for i, (s, q) in enumerate(where): first.setdefault(int(s), i)
    for a in map(int, sys.argv[1:]):
        f = E + f"s30/{a}.npz"
        if os.path.exists(f): continue
        t0 = time.time(); d, n, K, B = system(a); I = np.linalg.inv(K.astype(float) + np.eye(n + 3)); e = I @ B; b = e[:n] + 10 * e[n]; share = d["right"] / 8; sp = np.sqrt(share * (1 - share)); adv = (d["score"] - share) / sp; L0 = 1 / np.mean(1 / d["own"])
        def through(t): v = I @ np.r_[t, 0, 0, 0]; return (t - v[:n]) - 10 * v[n]                  # S t = t - I t for the responses, plus ten times the common part as in full.py
        m, m0 = through(adv / d["own"] * L0), through(adv); now = np.isin(d["step"], range(a + 1, a + 11)); r = np.flatnonzero(now); num = np.concatenate([np.arange(first[int(s)], first[int(s)] + (d["step"] == s).sum()) for s in np.unique(d["step"][now])]); assert (where[num, 1] == d["group"][r]).all()
        c = np.flatnonzero(np.isin(d["step"], range(11, 201))); cn = np.array([first[int(s)] for s in d["step"][c]]) + (np.arange(n) - np.searchsorted(d["step"], d["step"]))[c]; assert (where[cn, 1] == d["group"][c]).all()
        D = -(I[np.ix_(r, c)] + 10 * I[n, c][None]); pos = {int(x): j for j, x in enumerate(c)}; j = [pos[int(x)] for x in r]; dia = 1 + D[np.arange(len(r)), j]; D[np.arange(len(r)), j] = 0; sc = np.abs(D).max(1) / 127
        np.savez(f, rows=num, read=b[r] * sp[r], m=m[r] * sp[r], m0=m0[r] * sp[r], diag=dia.astype(np.float32), cols=cn, scale=sc.astype(np.float32), off=np.rint(D / sc[:, None]).astype(np.int8), own=d["own"][r], L0=L0, sp=sp[r], spc=sp[c], ownc=d["own"][c])
        g_ = read[num]; print(a, n, "responses, rows", len(r), "| against the stored reading: correlation %.6f, largest gap %.4f" % (np.corrcoef(b[r] * sp[r], g_)[0, 1], np.abs(b[r] * sp[r] - g_).max()), f"| {time.time() - t0:.0f} s, {int(open('/proc/self/status').read().split('VmHWM:')[1].split()[0]) / 1e6:.2f} GB", flush=True); del K, I, D; gc.collect()
