"""Which library texts were in view in a step taken as lost? evidence (base.py) -> classes of texts with the same testable tokens -> sampler (mc.c) -> probability per path or command"""
from base import *
import ctypes, re
from collections import Counter, defaultdict
C = ctypes.CDLL(os.path.dirname(os.path.abspath(__file__)) + "/mc.so"); P = lambda a: a.ctypes.data_as(ctypes.c_void_p)
lib = Library(); AT, TOK, NL = lib.at.astype(np.int64), lib.tok.astype(np.int64), len(lib); WHO = np.repeat(np.arange(NL), np.diff(AT))
PATH = re.compile(r"(?:(?<=\s)|^)((?:/|\./|\.\./)?[\w.\-+@]+(?:/[\w.\-+@]+)*)")
def entity(i):
    r = int(lib.repository[i]); kind = lib.kinds[lib.kind[i]]; call, x, _ = lib.texts[i]; x = " ".join(str(x).split())
    if call != "shell": return (r, "path", x.rstrip("/"))
    if kind == "file":
        for p in PATH.findall(re.sub(r"^cd /testbed\s*(&&|;)\s*", "", x)):
            if "/" in p or re.search(r"\.\w{1,5}$", p): return (r, "path", (p if p.startswith("/") else "/testbed/" + p.removeprefix("./")).rstrip("/"))
    return (r, "command", x)
_e = {}; ENT = np.zeros(NL, int); NAMES = []
for i in range(NL):
    k = entity(i); 
    if k not in _e: _e[k] = len(NAMES); NAMES.append(k)
    ENT[i] = _e[k]
TOP = {"PIL": "pillow", "Orange": "orange3", "pandas": "pandas", "numpy": "numpy", "scrapy": "scrapy", "tornado": "tornado", "aiohttp": "aiohttp", "pyramid": "pyramid", "datalad": "datalad", "coverage": "coveragepy"}
_known = defaultdict(Counter)
for i in range(NL):
    r_, k_, x_ = NAMES[ENT[i]]
    if k_ == "path" and r_ >= 0: _known[x_][r_] += 1
_to = {}
for q_, (r_, k_, x_) in enumerate(NAMES):
    if r_ < 0 and k_ == "path" and x_.count("/") >= 3:
        top_ = x_.split("/")[2]; n_ = _known[x_].most_common(1)[0][0] if _known.get(x_) else lib.repositories.index(TOP[top_]) if top_ in TOP and TOP[top_] in lib.repositories else -1
        if n_ >= 0:
            k = (n_, "path", x_)
            if k not in _e: _e[k] = len(NAMES); NAMES.append(k)
            _to[q_] = _e[k]
_map = np.arange(len(NAMES)); _map[list(_to)] = list(_to.values()); ENT = _map[ENT]
LV = {"mean": [.012, .13, .858], "maxrl": [.002, .07, .928]}
def infer(test, cl, run, u2=.002, prior=.01, allow=None, sweeps=400, burn=100, thin=5, seed=1, least=-7., extra=None):
    """test, cl from View.rows. allow: texts of the library that may be used. extra: additional log likelihood per token (dates)."""
    lu = [.963, .035, u2]; g = np.array([np.log(a / b) for a, b in zip(LV[run], lu)])[cl]; g = np.where(test, g, 0.)
    if extra is not None: g = g + extra
    c2 = test & (cl == 2); llr = np.bincount(WHO, g[TOK], NL); n2 = np.bincount(WHO, c2[TOK], NL)
    q = (n2 >= 1) & (llr + np.log(prior) > least)
    if allow is not None: q &= allow
    cand = np.flatnonzero(q); used = np.zeros(V, bool); groups = {}
    for i in cand:
        t = lib.tokens(i); t = t[test[t]]; groups.setdefault(t.astype(np.int32).tobytes(), []).append(int(i))
    keys = list(groups); K = len(keys)
    if K == 0: return dict(entities=[], texts=[], n2=int(c2.sum()), covered=0, K=0)
    toks = [np.frombuffer(k, np.int32) for k in keys]; allt = np.unique(np.concatenate(toks)); loc = np.zeros(V, np.int32); loc[allt] = np.arange(len(allt)); at = np.r_[0, np.cumsum([len(t) for t in toks])].astype(np.int32); tok = loc[np.concatenate(toks)].astype(np.int32); gg = g[allt].astype(np.float64)
    mult = np.array([len(groups[k]) for k in keys]); p = np.minimum(mult * prior, .5); lp = np.log(p / (1 - p)); pos = gg[tok] > 0; cls = np.repeat(np.arange(K), np.diff(at)); o = np.argsort(tok[pos], kind="stable"); tcl = cls[pos][o].astype(np.int32); tat = np.searchsorted(tok[pos][o], np.arange(len(allt) + 1)).astype(np.int32)
    ns = (sweeps - burn) // thin + 1; count = np.zeros(K, np.int32); samples = np.zeros(ns * 3000, np.int32); slen = np.zeros(ns, np.int32); on = np.zeros(K, np.uint8)
    n = C.run(K, len(allt), P(at), P(tok), P(gg), P(lp), P(tat), P(tcl), sweeps, burn, thin, ctypes.c_uint64(seed), P(count), P(samples), ns, P(slen), P(on)); ent = defaultdict(float); txt = defaultdict(float); cover = np.zeros(len(allt)); start = 0
    for s in range(n):
        A = samples[start:slen[s]]; start = slen[s]; miss = {}; c_ = np.zeros(len(allt), bool)
        for k in A:
            c_[tok[at[k]:at[k + 1]]] = True; mem = groups[keys[k]]; cn = Counter(ENT[i] for i in mem)
            for e, x in cn.items(): miss[e] = miss.get(e, 1.) * (1 - x / len(mem))
            for i in mem: txt[i] += 1 / len(mem) / n
        cover += c_ / n
        for e, x in miss.items(): ent[e] += (1 - x) / n
    best = {}
    for i, x in txt.items():
        e = ENT[i]
        if e not in best or (x, llr[i]) > (best[e][1], llr[best[e][0]]): best[e] = (i, x)
    out = [dict(e=int(e), p=round(min(1., x), 3), text=int(best[e][0]), ptext=round(best[e][1], 3), tokens=[int(t) for t in lib.tokens(best[e][0]) if test[t] and cl[t] == 2], n=[int((cl[t_] == j).sum()) for t_ in [lib.tokens(best[e][0])[test[lib.tokens(best[e][0])]]] for j in (2, 1, 0)], full=len(lib.tokens(best[e][0])), llr=round(float(llr[best[e][0]]), 1)) for e, x in sorted(ent.items(), key=lambda y: -y[1]) if x > .03]
    return dict(entities=out, n2=int(c2.sum()), covered=round(float(cover[(cl[allt] == 2)].sum()), 1), K=K, cover={int(t): round(float(x), 2) for t, x in zip(allt, cover) if cl[t] == 2})
