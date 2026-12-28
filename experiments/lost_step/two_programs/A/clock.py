"""At which update before the checkpoint was a row pushed? Exact rounding (bf16), one push, momentum .9. For every number close to zero the three stored values (before, at, ten steps after the checkpoint) give intervals; the final distance D has a prior
(gradient normal, Adam's saturation), the share 1 - .9^n of it lies before the checkpoint. Start value: exact if the row never moved before, else uniform in its rounding interval."""
import sys, time; from common import *; import math
ZG = np.arange(-9, 9.0005, .001); ZT = np.array([.5 * math.erfc(-z / 2 ** .5) for z in ZG])
def ndtr(x):
    k = (np.clip(x, -8.99, 8.99) + 9) * 1000; i = k.astype(np.int64); f = k - i; return ZT[i] * (1 - f) + ZT[i + 1] * f
WIDE = 2. ** -9; NS = np.arange(1, 45); SIG = np.exp(np.linspace(np.log(.05), np.log(60), 36)); QX = (np.arange(8) + .5) / 8
mag = lambda m: number(np.clip(m, 0, 0x7F7F).astype(np.uint16)).astype(np.float64)
def bounds(b):
    neg, m = (b >> 15) == 1, (b & 0x7FFF).astype(np.int64); v, up = mag(m), mag(m + 1); dn = np.where(m > 0, mag(np.maximum(m - 1, 0)), -up); lo, hi = (v + dn) / 2, (v + up) / 2; return np.where(neg, -hi, lo), np.where(neg, -lo, hi)
def share_table(t_b, ns=NS, after=40):
    """displacement before and after the checkpoint for a small gradient (epsilon rules) and a large one, exact Adam with counter t_b at the checkpoint"""
    out = []
    for n in ns:
        r = []
        for g in (1., 30.):
            m = v = a = e = 0.
            for j in range(n + after):
                m = .9 * m + (.1 * g if j == 0 else 0); v = .999 * v + (.001 * g * g if j == 0 else 0); t = max(t_b - n + 1 + j, 1); d = m / (1 - .9 ** t) / (np.sqrt(v / (1 - .999 ** t)) + 1); a, e = (a + d, e) if j < n else (a, e + d)
            r.append(a / (a + e))
        out.append(np.mean(r))
    return np.array(out)
def date_row(xa, xb, xn, fresh, shares, dmax):
    """log likelihood for every n in NS; also the scale of the movement (1e-6) and the number of informative numbers"""
    q = np.flatnonzero((xa & 0x7FFF) < (int(np.float32(WIDE).view(np.uint32)) >> 16)); x0 = number(xa[q]).astype(np.float64); la, ha = bounds(xa[q]); (l1, h1), (l2, h2) = bounds(xb[q]), bounds(xn[q]); X = x0[:, None] if fresh else la[:, None] + (ha - la)[:, None] * QX
    l1, h1, l2, h2 = [(u[:, None] - X) * 1e6 for u in (l1, h1, l2, h2)]; inv = lambda d: np.where(np.abs(d) >= .999 * dmax, np.sign(d) * 1e4, d * dmax / np.maximum(dmax - np.abs(d), 1e-9))
    F = np.array([np.log(np.maximum((ndtr(inv(h2) / s) - ndtr(inv(l2) / s)).mean(1), 1e-9)).sum() for s in SIG]); s = SIG[int(F.argmax())]; L = np.empty(len(NS))
    for k, sh in enumerate(shares):
        lo, hi = np.maximum(l2, (l1 - .004) / sh), np.minimum(h2, (h1 + .004) / sh); p = np.where(hi > lo, ndtr(inv(hi) / s) - ndtr(inv(lo) / s), 0).mean(1); L[k] = np.log(np.maximum(p, 1e-7)).sum()
    return L, s, len(q)
class Clock:
    def __init__(self, c, st):
        self.c, self.st = c, st; b = st.b; mean = c.info["run"] == "mean"; self.t_b = 4 * (b - 50) + 1 if mean and b > 50 else 4 * b; self.shares = share_table(self.t_b); self.dmax = 31.6 * np.sqrt(1 - .999 ** self.t_b)
        self.at = {int(w): i for i, w in enumerate(c.rows)}; self.moved = np.zeros(V, bool)
        for k in c.changed:
            if k <= st.a: self.moved |= c.changed[k] > 0
    def date(self, w):
        i = self.at[int(w)]; c, st = self.c, self.st; return date_row(c.bits[st.a][i], c.bits[st.b][i], c.bits[st.nx][i], not self.moved[int(w)], self.shares, self.dmax)
if __name__ == "__main__":
    from collections import Counter
    for n in sys.argv[1:]:
        t0 = time.time(); c = Case(f"case_{n}"); st = Step(c); K = Clock(c, st); cnt = np.zeros(V, int); who = np.zeros(V, int)
        for s in st.win:
            q = c.log[s].view_trained > 0; cnt += q
            if s > st.a: who[q] = s
        known = [int(w) for w in c.rows if cnt[w] == 1 and who[w] > 0 and not st.N[w] and st.db[w] >= 5]; rng = np.random.default_rng(1); known = list(rng.permutation(known))[:150]; res = []
        for w in known:
            L, s, m = K.date(w); hi = int(L.argmax()) + 1; true = who[w]; e = 4 * (st.b - true); step = np.array([np.logaddexp.reduce(L[4 * j:4 * j + 4]) for j in range(10)]); d = st.b - int(step.argmax()); res.append((true, d, hi, s, step[(st.b - true)] - step.max(), int((L > L.max() - 3).sum())))
        r = np.array(res, float); print(f"case {n} {c.info['run']}: known rows {len(r)} | right step {np.mean(r[:, 0] == r[:, 1]):.2f}, within one {np.mean(abs(r[:, 0] - r[:, 1]) <= 1):.2f} | {time.time() - t0:.0f}s"); 
        for s in sorted(set(r[:, 0])): q = r[:, 0] == s; print(f"    step {int(s)}: {q.sum()} rows, dated {dict(sorted(Counter(r[q, 1].astype(int)).items()))}, mean size {np.median(r[q, 3]):.1f}")
        U = [int(w) for w in np.flatnonzero(st.pushed) if int(w) in K.at and not st.N[w]]; out = []
        for w in U: L, s, m = K.date(w); out.append((w, int(L.argmax()) + 1, s, *L))
        o = np.array(out); np.save(f"dates_{n}.npy", o.astype(np.float32)); step = np.array([[np.logaddexp.reduce(x[3 + 4 * j:7 + 4 * j]) for j in range(11)] for x in o]); d = st.b - step.argmax(1); print(f"   unexplained rows {len(U)}: dated {dict(sorted(Counter(d.tolist()).items()))} (hidden {st.h}); sharp (3 units over any other step): {dict(sorted(Counter(d[np.sort(step, 1)[:, -1] - np.sort(step, 1)[:, -2] > 3].tolist()).items()))} | best n {dict(sorted(Counter(o[:, 1].astype(int).tolist()).items()))} | {time.time() - t0:.0f}s", flush=True)
        del c, K
