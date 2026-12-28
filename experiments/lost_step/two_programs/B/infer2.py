"""second engine: graded evidence per token, base rate per token for sources outside the library, sampler as before"""
from infer import *
from calib import ED, bin_, HID
LRT = dict(np.load(os.path.dirname(os.path.abspath(__file__)) + "/lr.npz"))
def temper(g, k, d):
    """tokens seen shortly before the checkpoint go on moving together: no evidence for a new push from them (k <= 1), little for k = 2, 3"""
    g = np.where(k <= 1, np.minimum(g, 0.), g); return np.where((k == 2) | (k == 3), np.minimum(g, np.where(d >= 1, 2.5, .3)), g)
def evidence(VT, CH, s, run, own=None, clean=False):
    """VT: step -> bool[V] trained views of the logged steps; CH: checkpoint -> changed. own: for practice the true view of s (rows that the hidden steps moved are then taken out). returns log LR per token (0 = says nothing), state"""
    a = (s - 1) // 10 * 10; b, p = a + 10, s - (s - 1) // 10 * 10; ins = [q for q in range(a + 1, b + 1) if q in VT and q != s]; pre = [q for q in range(max(1, a - 19), a + 1) if q in VT]; nxt = [q for q in range(b + 1, b + 11) if q in VT]
    last = np.full(V, -99)
    for q in pre + ins: last[VT[q]] = q
    zero = np.zeros(V, int); ch, pr, nx = CH[b], CH.get(a, zero), CH.get(b + 10, zero); g = np.zeros(V); inside = last > a; k = a - last; k = np.where(k >= 20, 10, np.clip(k, 0, 9)); g_ = LRT[f"lr_{run}_{'early' if p <= 8 else p}"][k, bin_(ch), bin_(pr)]; g_ = temper(g_, k, bin_(ch) - bin_(pr)); g_ = np.where((k == 10) & (bin_(ch) - bin_(pr) <= -3), np.minimum(g_, 0.), g_); g = np.where(inside, 0., g_); kind = np.where(inside, 0, 1)
    if p >= 9 and b + 10 in CH and len(nxt) >= 9:
        N = np.zeros(V, bool)
        for q in nxt: N |= VT[q]
        j = b - last; j = np.where(j >= 20, 10, np.clip(j, 0, 9)); l = LRT[f"lr_{run}_late{p}"][j, bin_(nx), bin_(ch)]; l = temper(l, j, bin_(nx) - bin_(ch)); old = bin_(pr) - np.maximum(bin_(ch), bin_(nx)) >= 3; l = np.where(old, np.minimum(l, 0.), l); ok = ~N; g = np.where(ok, l, g); kind = np.where(ok, 2, kind)
        if p == 9: g = np.where(ok & (j == 0) , 0., g)                                    # a view in step 10 hides step 9
    g[SPECIAL:] = 0; kind[SPECIAL:] = 0
    if own is not None: g = np.where(~own & (g > (2 if clean else .3)), 0., g) if not clean else g
    return g, kind, dict(a=a, b=b, place=p)
def rate(VT, s, lo=None, hi=None):
    """share of the logged steps of the window that had the token in a trained view"""
    q = [x for x in VT if x != s and (lo is None or lo <= x <= hi)]; return sum(VT[x].astype(np.float32) for x in q), len(q)
def infer2(g, n, N, prior=.01, rho=.3, allow=None, sweeps=600, burn=150, thin=5, seed=1, least=-6., lp_text=None, floor=-4.5):
    r = rho * (n + .2) / (N + 2.); L = np.exp(np.clip(g, -20, 20)); gain = np.where(g == 0, 0., np.log(L) - np.log(1 - r + r * L)); gain = np.maximum(gain, floor); up = gain > 1.; use = gain != 0
    llr = np.bincount(WHO, gain[TOK], NL); n2 = np.bincount(WHO, up[TOK], NL); lp0 = np.full(NL, np.log(prior)) if lp_text is None else lp_text; q = (n2 >= 1) & (llr + lp0 > least)
    if allow is not None: q &= allow
    cand = np.flatnonzero(q); groups = {}
    for i in cand: t = lib.tokens(i); t = t[use[t]]; groups.setdefault(t.astype(np.int32).tobytes(), []).append(int(i))
    keys = list(groups); K = len(keys)
    if K == 0: return dict(entities=[], K=0, up=int(up.sum()))
    toks = [np.frombuffer(k, np.int32) for k in keys]; allt = np.unique(np.concatenate(toks)); loc = np.zeros(V, np.int32); loc[allt] = np.arange(len(allt)); at = np.r_[0, np.cumsum([len(t) for t in toks])].astype(np.int32); tok = loc[np.concatenate(toks)].astype(np.int32); gg = gain[allt].astype(np.float64)
    p = np.array([min(.6, np.exp(lp0[groups[k]]).sum()) for k in keys]); lp = np.log(p / (1 - p)); pos = gg[tok] > .5; cls = np.repeat(np.arange(K), np.diff(at)); o = np.argsort(tok[pos], kind="stable"); tcl = cls[pos][o].astype(np.int32); tat = np.searchsorted(tok[pos][o], np.arange(len(allt) + 1)).astype(np.int32)
    ns = (sweeps - burn) // thin + 1; count = np.zeros(K, np.int32); samples = np.zeros(ns * 4000, np.int32); slen = np.zeros(ns, np.int32); on = np.zeros(K, np.uint8)
    m = C.run(K, len(allt), P(at), P(tok), P(gg), P(lp), P(tat), P(tcl), sweeps, burn, thin, ctypes.c_uint64(seed), P(count), P(samples), ns, P(slen), P(on)); ent = defaultdict(float); txt = defaultdict(float); start = 0; w_ = [np.exp(lp0[groups[k]]) / np.exp(lp0[groups[k]]).sum() for k in keys]; act = 0.
    share = [Counter() for _ in keys]
    for k in np.flatnonzero(count): 
        for i, x in zip(groups[keys[k]], w_[k]): share[k][ENT[i]] += x; txt[i] += x * count[k] / m
    for s in range(m):
        A = samples[start:slen[s]]; start = slen[s]; miss = {}; act += len(A) / m
        for k in A:
            for e, x in share[k].items(): miss[e] = miss.get(e, 1.) * (1 - x)
        for e, x in miss.items(): ent[e] += (1 - x) / m
    best = {}
    for i, x in txt.items():
        e = ENT[i]
        if e not in best or (x, llr[i]) > best[e][1:]: best[e] = (i, x, llr[i])
    out = []
    for e, x in sorted(ent.items(), key=lambda y: -y[1]):
        if x < .05: break
        i = best[e][0]; t = lib.tokens(i); u = t[use[t]]; out.append(dict(e=int(e), p=round(min(1., x), 3), text=int(i), ptext=round(best[e][1], 3), tokens=[int(v) for v in t if up[v]], n=[int((gain[u] > 1).sum()), int((np.abs(gain[u]) <= 1).sum()), int((gain[u] < -1).sum())], full=len(t), llr=round(float(llr[i]), 1), top=int((gain[u] > 4).sum())))
    return dict(entities=out, K=K, up=int(up.sum()), active=round(act, 1))
