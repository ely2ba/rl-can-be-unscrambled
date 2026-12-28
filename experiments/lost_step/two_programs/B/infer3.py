"""third engine: every text in view also has an update (1 to 4); tokens with a date fit only the right one. Practice: dates simulated from the prompt of the response (all responses to a prompt share the update), with the error of the clock"""
from infer2 import *
C2 = ctypes.CDLL(os.path.dirname(os.path.abspath(__file__)) + "/mc2.so")
def infer3(g, n, N, D=None, prior=.01, rho=.3, eps=.08, allow=None, sweeps=700, burn=200, thin=5, seed=1, least=-6., floor=-4.5, U=4, weight=None):
    """D: dict token -> log likelihood of the four updates (or None)"""
    r = rho * (n + .2) / (N + 2.); L = np.exp(np.clip(g, -20, 20)); gain = np.where(g == 0, 0., np.log(L) - np.log(1 - r + r * L)); gain = np.maximum(gain, floor); up = gain > 1.; use = gain != 0; lam = np.zeros((V, U))
    if D:
        for t, l in D.items(): l = np.asarray(l, float); q = np.exp(l - l.max()); q /= q.sum(); lam[t] = np.log((1 - eps) * U * q + eps)
    dated = (lam != 0).any(1); best_llr = (np.maximum(gain[TOK][:, None] + np.where(up[TOK][:, None], lam[TOK], 0.), floor)); llr_u = np.stack([np.bincount(WHO, best_llr[:, u], NL) for u in range(U)], 1); del best_llr; llr = llr_u.max(1); n2 = np.bincount(WHO, up[TOK], NL); lp0 = np.log(prior) + (0. if weight is None else weight); lp0 = np.broadcast_to(lp0, NL)
    q = (n2 >= 1) & (llr + lp0 > least)
    if allow is not None: q &= allow
    cand = np.flatnonzero(q); groups = {}
    for i in cand: t = lib.tokens(i); t = t[use[t]]; groups.setdefault(t.astype(np.int32).tobytes(), []).append(int(i))
    keys = list(groups)
    if not keys: return dict(entities=[], K=0, up=int(up.sum()))
    ct, cg, cu, ck = [], [], [], []
    for k, key in enumerate(keys):
        t = np.frombuffer(key, np.int32); h = up[t]; us = range(U) if (dated[t] & h).any() else (-1,)
        for u in us: e = gain[t] + (np.where(h, lam[t, u], 0.) if u >= 0 else 0.); e = np.maximum(e, floor); ct.append(t); cg.append(e); cu.append(u); ck.append(k)
    K = len(ct); allt = np.unique(np.concatenate(ct)); loc = np.zeros(V, np.int32); loc[allt] = np.arange(len(allt)); at = np.r_[0, np.cumsum([len(t) for t in ct])].astype(np.int32); tok = loc[np.concatenate(ct)].astype(np.int32); ge = np.concatenate(cg).astype(np.float64); pk = np.array([min(.6, np.exp(lp0[groups[k]]).sum()) for k in keys]); p = np.array([pk[k] / (U if u >= 0 else 1) for k, u in zip(ck, cu)]); lp = np.log(p / (1 - p))
    pos = (gain[allt] > .5)[tok]; cls = np.repeat(np.arange(K), np.diff(at)); o = np.argsort(tok[pos], kind="stable"); tcl = cls[pos][o].astype(np.int32); tat = np.searchsorted(tok[pos][o], np.arange(len(allt) + 1)).astype(np.int32); ns = (sweeps - burn) // thin + 1; count = np.zeros(K, np.int32); samples = np.zeros(ns * 4000, np.int32); slen = np.zeros(ns, np.int32); on = np.zeros(K, np.uint8)
    m = C2.run(K, len(allt), P(at), P(tok), P(ge), P(lp), P(tat), P(tcl), sweeps, burn, thin, ctypes.c_uint64(seed), P(count), P(samples), ns, P(slen), P(on)); ent = defaultdict(float); eu = defaultdict(lambda: np.zeros(U)); txt = defaultdict(float); start = 0; share = {}
    for k in np.flatnonzero(count):
        mem = groups[keys[ck[k]]]; w = np.exp(lp0[mem]); w = w / w.sum(); share[k] = Counter()
        for i, x in zip(mem, w):
            share[k][ENT[i]] += x; txt[i] += x * count[k] / m
            if cu[k] >= 0: eu[ENT[i]][cu[k]] += x * count[k] / m
    for s in range(m):
        A = samples[start:slen[s]]; start = slen[s]; miss = {}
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
        i = best[e][0]; t = lib.tokens(i); u = t[use[t]]; h = t[up[t]]; w = eu[e]; b = int(w.argmax()) if w.sum() > 0 else -1; fit = [int((lam[h][:, b][dated[h]] > 0).sum()), int(dated[h].sum())] if b >= 0 else [0, 0]
        out.append(dict(e=int(e), p=round(min(1., x), 3), text=int(i), ptext=round(best[e][1], 3), tokens=[int(v) for v in h], n=[int((gain[u] > 1).sum()), int((np.abs(gain[u]) <= 1).sum()), int((gain[u] < -1).sum())], full=len(t), llr=round(float(np.maximum(gain[u], floor).sum()), 1), top=int((gain[u] > 4).sum()), update=b + 1 if b >= 0 else 0, pupdate=round(float(w.max() / max(1e-9, w.sum())), 2), fit=fit, llrd=round(float(llr[i]), 1)))
    return dict(entities=out, K=K, up=int(up.sum()))
def simulate(l, g, right=.9, rng=None, spread=1, can=None):
    """dates for a practice step: every prompt gets an update by lot; tokens with evidence get the likelihood of the clock: right update with the given chance, else a neighbour"""
    rng = rng or np.random.default_rng(l.prompt.sum() + len(l.view_pairs)); up = rng.integers(0, 4, 64); p = l.view_pairs; p = p[l.trained[p[:, 1]] > 0]; by = defaultdict(set)
    for t, r in p:
        if g[t] > 1: by[int(t)].add(int(up[l.prompt[r] % 64]))
    D = {}
    for t in np.flatnonzero((g > 1) if can is None else (g > 1) & can):
        s = by.get(int(t)); 
        if s is None: s = {int(rng.integers(0, 4))}
        x = np.full(4, -6.)
        c = np.mean(list(s)); c = c if rng.random() < right else c + rng.choice([-1, 1]); x = -1.5 * np.abs(np.arange(4) - c) * 2; D[int(t)] = x
    return D, up
