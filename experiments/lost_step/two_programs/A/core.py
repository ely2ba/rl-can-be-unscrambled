"""Second version. State of every token in the interval of the (hidden or practice) step: +1 pushed by this step, -1 not pushed, 0 cannot be judged; with token-specific base rates.
Judged are tokens without a trained view in the other logged steps of the interval whose last trained view before lies at least 3 steps before the interval (or nowhere in the 20 steps)."""
from keys import *
class State:
    def __init__(self, c, lost=None, dates=None):
        I = c.info; self.c, self.run, self.h, self.a, self.b, self.nx = c, I["run"], I["missing_step"], I["checkpoint_before"], I["checkpoint_after"], I["checkpoint_after"] + 10; a, b, nx = self.a, self.b, self.nx; self.s = s0 = lost or self.h; self.k = I["updates_from_the_missing_step_to_the_checkpoint"][0] - 1 if not lost else 4 * (b - lost)
        inside = np.zeros(V, bool); last = np.full(V, -99); N = np.zeros(V, bool)
        for s in range(b - 19, b + 1):
            if s == s0 or s not in c.log: continue
            q = c.log[s].view_trained > 0
            if s > a: inside |= q
            else: last[q] = s
        for s in range(b + 1, nx + 1):
            if s in c.log: N |= c.log[s].view_trained > 0
        da, db, dn = (c.changed[k].astype(int) for k in (a, b, nx)); self.da, self.db, self.dn, self.N, self.last, self.inside = da, db, dn, N, last, inside; hist = np.zeros(V, int); cnt = np.zeros(V, int); prev = np.zeros(V, int); K = 0
        for k in sorted(c.changed):
            x = c.changed[k].astype(int)
            if k <= a: hist += x
            if k != b and not (k == nx and self.k <= 7): cnt += (x >= 12) & (x > .15 * prev + 2); K += 1
            prev = x
        self.hist, self.cnt, self.virgin = hist, cnt, hist == 0
        gap = np.where(last > 0, a - last, 99); tail = np.where(gap < 90, .9 ** (4 * np.clip(gap, 0, 30) + 1), .015); judge = ~inside & (gap >= 3); near = self.k <= 7; two = near & ~N; tot = db + np.where(two, dn, 0); left = da * tail / np.maximum(1 - tail, .2)                   # numbers that older pushes may still turn
        if near: left = left * 1.1
        up = np.where(self.virgin, tot >= 2, tot >= np.maximum(7, 3 * left + 5)) & (db >= 1); no = np.where(self.virgin, tot == 0, tot <= np.maximum(2, 1.6 * left + 2)); self.tot = tot; self.left = left
        if lost:                                                               # rows the hidden step pushed are no evidence about the practice step
            mine = c.log[lost].view_trained > 0; up_h = up & ~mine; judge = judge & ~up_h
        self.pushed = judge & up; self.still = judge & no & ~up; self.open = judge & ~self.pushed & ~self.still; self.judge = judge
        if dates is not None:
            for w in dates: self.pushed[w] = False
        j = judge; cl = np.minimum(cnt, 12) + np.where(gap < 90, 13, 0); n1 = np.bincount(cl[j], minlength=26); p1 = np.bincount(cl[j & self.pushed], minlength=26); tot1 = p1.sum() / max(n1.sum(), 1); rate = np.zeros(26); r = tot1 * .3
        for x in range(13): r = (p1[x] + p1[x + 13] + 8 * max(r, 1e-5)) / (n1[x] + n1[x + 13] + 8); rate[x] = rate[x + 13] = r
        self.rate = np.clip(rate[cl], 3e-5, .5); self.rates = rate[:13]; q1 = .93 if self.run == "maxrl" else .86; self.q1 = q1; W = np.zeros(V, np.float32); W[self.pushed] = np.log(q1 / self.rate[self.pushed]); W[self.still] = np.log((1 - q1) / (1 - self.rate[self.still])) ; W[self.open] = -.7; self.W = W
class Finder:
    def __init__(self):
        self.lib = lib = Library(); self.key, self.names = make_keys(lib); self.nkey = np.bincount(self.key); self.kinds = np.array(lib.kinds)[lib.kind]; self.at = lib.at[:-1].astype(np.int64); self.ln = np.diff(lib.at); self.base, self.bykey = {}, {}; o = np.argsort(self.key, kind="stable"); e = np.searchsorted(self.key[o], np.arange(len(self.names) + 1)); self.order, self.edge = o, e
        for j, q in enumerate(self.names):
            if q[1] == "path": self.base.setdefault(q[2].rsplit("/", 1)[-1], []).append(j)
        self.prior = np.select([np.isin(self.kinds, ["file", "folder"]), self.kinds == "edit", np.isin(self.kinds, ["search", "listing"])], [0., -.7, -1.5], -2.); shell = np.array([t[0] == "shell" for t in lib.texts]); self.prior[(self.kinds == "file") & shell] -= .7; self.prior += .25 * np.log(np.minimum(self.nkey[self.key], 60))
    def of(self, j): return self.order[self.edge[j]:self.edge[j + 1]]
    def add(self, x): return np.add.reduceat(np.r_[x[self.lib.tok].astype(np.float32), np.float32(0)], self.at) * (self.ln > 0)
    def greedy(self, st, r=None, alive=None, stop=2, floor=6., most=120, still_cap=None):
        """r: evidence of the clock per token and update (V, 4) or None"""
        left = st.pushed.copy(); neg = self.add(np.where(st.pushed, 0, st.W)); npush = self.add(st.pushed); nst = self.add(st.still); nop = self.add(st.open); out = []; rem = np.ones(len(self.key), bool)
        for g in range(most):
            k = self.add(left); pos = self.add(np.where(left, st.W, 0))
            if r is not None: T4 = np.stack([self.add(np.where(left, r[:, u], 0)) for u in range(4)], 1); co = np.maximum(T4.max(1) - 1.2, -4 * k)
            else: co = 0
            ev = pos + neg + co; score = ev + self.prior; bad = (k < stop) | (~alive if alive is not None else False); s2 = np.where(bad, -1e9, score); i = int(s2.argmax()); s1 = float(s2[i])
            if s1 < floor: break
            key = self.key; sc = s2.copy(); sc[key == key[i]] = -1e9; riv = []
            for _ in range(5):
                j = int(sc.argmax())
                if sc[j] < 4 or k[j] < .5 * min(k[i], 6): break
                riv.append(self.entry(j, score, k, nst, nop)); sc[key == key[j]] = -1e9
            tw = []; nm = self.names[key[i]]
            if nm[1] == "path":
                for j_ in self.base.get(nm[2].rsplit("/", 1)[-1], []):
                    if j_ == key[i]: continue
                    h = self.of(j_); h = h[alive[h]] if alive is not None else h
                    if not len(h): continue
                    j = int(h[np.argmax(score[h] - 1e6 * (k[h] < 1))])
                    if k[j] >= .6 * k[i]: tw.append(self.entry(j, score, k, nst, nop))
                tw.sort(key=lambda x: -x["score"])
            w = self.lib.tokens(i); e = w[left[w]]; o = self.entry(i, score, k, nst, nop); o.update(pushed=int(npush[i]), kind=str(self.kinds[i]), size=int(self.ln[i]), rows=[int(x) for x in e], old=[int(x) for x in w[st.pushed[w] & ~left[w]]], stillrows=[int(x) for x in w[st.still[w]]], openrows=[int(x) for x in w[st.open[w]]], rivals=riv, twins=tw, keysize=int(self.nkey[key[i]]), virgin=int(st.virgin[e].sum()))
            if r is not None: u = T4[i]; o.update(update=int(u.argmax()), u4=[round(float(x), 1) for x in u - u.max()], clock=round(float(u.max()), 1))
            out.append(o); left[w] = False
        return out, left
    def entry(self, j, score, k, nst, nop): return dict(text=int(j), key=int(self.key[j]), score=round(float(score[j]), 1), new=int(k[j]), still=int(nst[j]), open=int(nop[j]))
