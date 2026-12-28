import sys, time, json; t0 = time.time()
from cands import *
from practice2 import strict_u
from collections import Counter
F = Finder(); lib, key, names = F.lib, F.key, F.names; cov = np.load("cover.npz"); times = np.zeros(len(lib), np.int16)
for k in cov.files: z = cov[k]; times[z[z[:, 3] > 0, 0]] += 1
def norm(q): return q[2] if q[1] == "path" else re.sub(r"/(?=\s|$)", "", re.sub(r"[\"']", "", q[2]))
NK = [(q[0], q[1], norm(q)) for q in names]; ids = {k: j for j, k in enumerate(dict.fromkeys(NK))}; nk = np.array([ids[k] for k in NK]); NN = list(ids)
if __name__ == "__main__":
    for n in sys.argv[1:]:
        R = json.load(open(f"p3_{n}.json")); c = Case(f"case_{n}"); run = c.info["run"]; out = []
        for s in sorted({o["step"] for o in R}):
            G = [o for o in R if o["step"] == s and o["kind"] in ("search", "listing") and o["new"] >= 3]
            if not G: continue
            st = State(c, s); z = cov[f"{run}_{s:03d}"]; mine = np.zeros(len(lib), bool); mine[z[z[:, 3] > 0, 0]] = True; alive = ~(mine & (times == 1)); neg = F.add(np.where(st.pushed, 0, st.W)); g = z[(z[:, 2] > 0) & (z[:, 1] >= 3), 0]; sure = set(nk[key[g[times[g] == 1]]].tolist()); L = c.log[s]; cache = {}
            for o in G:
                w = np.array(o["rows"]); q = np.zeros(V, bool); q[w] = True; k = F.add(q); sc = F.add(np.where(q, st.W, 0)) + neg; full = (k >= .8 * len(w)) & alive; ok = np.flatnonzero(full & (sc >= sc[full].max() - 6)); C = Counter(nk[key[ok]].tolist()); best = C.most_common(1)[0]; T = nk[o["key"]]; same = [j for j in np.unique(key[ok]).tolist() if nk[j] == T]; u = max((strict_u(L, z, j, cache) for j in same), default=(0, 0)); vs = int(st.virgin[np.array(o["stillrows"], int)].sum()) if o["stillrows"] else 0
                out.append(dict(run=run, kind=o["kind"], rows=len(w), score=o["score"], n=len(ok), own=C.get(T, 0), share=C.get(T, 0) / len(ok), files=sum(v for j, v in C.items() if NN[j][1] == "path") / len(ok), still=o["still"], virginstill=vs, state="sure" if T in sure else "own" if u[0] >= 1 else "open" if u[1] >= 2 else "no", cmd=NN[T][2][:120]))
            print(n, s, f"{time.time() - t0:.0f}s", flush=True)
        json.dump(out, open(f"sm_{n}.json", "w")); del c
