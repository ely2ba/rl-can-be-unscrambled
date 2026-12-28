"""Practice, second round: groups down to two tokens, with context (other names already found in the same repository) and the strict truth (explains tokens of a trained response that no text of another key shown by it explains)."""
import sys, time, json; t0 = time.time()
from practice import *
def strict_u(L, z, k_, cache):
    if "T" not in cache:
        good = z[(z[:, 2] > 0) & (z[:, 1] >= 1)]; T = good[:, 0]; few = (L.view_all > 0) & (L.view_all <= FEW); A = lib.at.astype(np.int64); k = A[T + 1] - A[T]; idx = np.repeat(A[T], k) + (np.arange(k.sum()) - np.repeat(np.cumsum(k) - k, k)); tk = lib.tok[idx]; ow = np.repeat(np.arange(len(T)), k); q = few[tk]; tk, ow = tk[q], ow[q]
        cache.update(T=T, tk=tk, ow=ow, nf=np.bincount(ow, minlength=len(T)), tr=L.trained.astype(bool), v={}, P=L.view_pairs)
    T, tk, ow, nf, tr, P = (cache[x] for x in ("T", "tk", "ow", "nf", "tr", "P")); a = np.flatnonzero(key[T] == k_)
    if not len(a): return 0, 0
    b = a[nf[a].argmax()]; w = tk[ow == b]; c = P[np.isin(P[:, 0], w)]; rs = np.flatnonzero((np.bincount(c[:, 1], minlength=512) == len(w)) & tr); best = 0
    for r in rs[:12]:
        r = int(r)
        if r not in cache["v"]: v = np.zeros(V, bool); v[P[P[:, 1] == r, 0]] = True; cache["v"][r] = np.bincount(ow, v[tk], len(T)).astype(int) == nf
        sh = cache["v"][r]; same = key[T] == k_; other = np.zeros(V, bool); other[tk[(sh & ~same)[ow]]] = True; allk = np.zeros(V, bool); allk[tk[(sh & same)[ow]]] = True; best = max(best, int((allk & ~other).sum()))
    return best, len(w)
if __name__ == "__main__":
    res = []
    for n in sys.argv[1:]:
        c = Case(f"case_{n}"); run = c.info["run"]
        for s in [x for x in range(c.info["checkpoint_before"] + 1, c.info["checkpoint_after"] + 1) if x in c.log]:
            st = Step(c, s); k = f"{run}_{s:03d}"; z = cov[k]; mine = np.zeros(len(lib), bool); mine[z[z[:, 3] > 0, 0]] = True; alive = ~(mine & (times == 1)); out, left = greedy(st, alive, most=90, stop=2, floor=5); cache = {}; repos = {}
            for o in out:
                r = names[o["key"]][0]; o["context"] = repos.get(r, 0); o["u"], o["cover"] = strict_u(c.log[s], z, o["key"], cache); o.update(case=n, run=run, step=s, k=st.k); w = np.array(o["rows"]); d = c.log[s].view_pairs; q = np.isin(d[:, 0], w); t = c.log[s].trained[d[q, 1]].astype(bool); o["one"] = int(np.bincount(d[q, 1][t], minlength=1).max()) if t.any() else 0
                if o["score"] > 25: repos[r] = repos.get(r, 0) + 1
            res += out
        json.dump(res, open(f"small_{'_'.join(sys.argv[1:])}.json", "w")); print(n, len(res), f"{time.time() - t0:.0f}s", flush=True); del c
