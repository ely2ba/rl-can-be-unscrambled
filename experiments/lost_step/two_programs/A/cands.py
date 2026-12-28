"""For a group of rows: every file or command (key) that explains at least 60 % of them, with its evidence on these rows, the tokens that speak against it, and its prior."""
from core import *
def candidates(F, st, rows, r=None, alive=None, least=.6, keep=12):
    lib = F.lib; w = np.array(rows); q = np.zeros(V, bool); q[w] = True; k = F.add(q); neg = F.neg if getattr(F, "neg_of", None) is st else None
    if neg is None: neg = F.neg = F.add(np.where(st.pushed, 0, st.W)); F.nst = F.add(st.still); F.nop = F.add(st.open); F.neg_of = st; F.extra = F.add(np.where(st.pushed, st.W, 0))
    ev = F.add(np.where(q, st.W, 0)); T4 = 0
    if r is not None: T4 = np.maximum(np.stack([F.add(np.where(q, r[:, u], 0)) for u in range(4)], 1).max(1), -4 * k)
    s = ev + neg + F.prior + T4; ok = (k >= least * len(w)) & (alive if alive is not None else True); s = np.where(ok, s, -1e9); out = []
    idx = np.flatnonzero(ok); idx = idx[np.argsort(-s[idx], kind="stable")]; seen = set()
    for i in idx[:4000]:
        j = int(F.key[i])
        if j in seen: continue
        seen.add(j); out.append(dict(text=int(i), key=j, score=round(float(s[i]), 1), rows=int(k[i]), still=int(F.nst[i]), open=int(F.nop[i]), more=round(float(F.extra[i] - ev[i]), 1)))
        if len(out) >= keep: break
    return out
