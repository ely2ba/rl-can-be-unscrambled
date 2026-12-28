"""Every logged step of the interval treated as lost: greedy names against what trained responses of the step had in view. Library without the texts that only this step shows (as far as my folders tell)."""
import sys, time, json; t0 = time.time()
from keys import *
lib = Library(); key, names = make_keys(lib); nkey = np.bincount(key); at = lib.at[:-1].astype(np.int64); ln = np.diff(lib.at); kinds = np.array(lib.kinds)[lib.kind]
print("keys", len(names), f"{time.time() - t0:.0f}s", flush=True)
cov = np.load("cover.npz"); times = np.zeros(len(lib), np.int16); last = np.full(len(lib), "", dtype="U9")
for k in cov.files:
    z = cov[k]; q = z[(z[:, 3] > 0), 0]; times[q] += 1; last[q] = k
own = lambda q: np.add.reduceat(np.r_[q[lib.tok].astype(np.int32), 0], at) * (ln > 0)
def greedy(st, alive, most=60, stop=4, pin=.85, floor=8):
    m, z, l = table(lib, st); base = max(st.pushed.sum() / max(st.testable.sum(), 1), 1e-4); left = st.pushed.copy(); out = []; P1, P0 = np.log(pin / base), np.log((1 - pin) / (1 - base)); pen = (z + .5 * l) * P0
    for g in range(most):
        k = own(left); score = np.where(alive, k * P1 + pen, -1e9); i = int(score.argmax()); s1 = score[i]
        if k[i] < stop or s1 < floor: break
        tie = np.flatnonzero(score >= s1 - 1e-6); 
        if len(tie) > 1:                                                     # equal texts: prefer an opened file, then the most common key
            o = [((kinds[j] == "file") * 4 + (kinds[j] == "folder") * 4 + (kinds[j] == "search") + (kinds[j] == "listing") * 2 + (lib.texts[j][0] == "view") * 1, int(nkey[key[j]]), -int(ln[j]), int(j)) for j in tie]; i = max(o)[3]
        w = lib.tokens(i); e = w[left[w]]; other = np.where(key != key[i], score, -1e9); r = int(other.argmax()); kr = k[r]
        out.append(dict(text=i, key=int(key[i]), kind=str(kinds[i]), new=int(k[i]), pushed=int(m[i]), still=int(z[i]), little=int(l[i]), size=int(ln[i]), score=float(s1), margin=float(s1 - other[r]), rival=r, rivalkind=str(kinds[r]), rivalnew=int(kr), ties=len(tie), keysize=int(nkey[key[i]]), rows=[int(x) for x in e])); left[w] = False
    return out, left
if __name__ == "__main__":
    res = []
    for n in sys.argv[1:]:
        c = Case(f"case_{n}"); run = c.info["run"]
        for s in [None] + [x for x in range(c.info["checkpoint_before"] + 1, c.info["checkpoint_after"] + 1) if x in c.log]:
            st = Step(c, s); alive = np.ones(len(lib), bool)
            if s:
                k = f"{run}_{s:03d}"; z = cov[k]; mine = np.zeros(len(lib), bool); mine[z[z[:, 3] > 0, 0]] = True; alive = ~(mine & (times == 1)); good = z[z[:, 2] > 0]; best = {}
                for i, nf in good[:, :2]: best[int(key[i])] = max(best.get(int(key[i]), 0), int(nf))
            out, left = greedy(st, alive); d = c.log[s].view_pairs if s else None
            for o in out:
                o.update(case=n, run=run, step=s or st.h, hidden=not s, k=st.k)
                if s:
                    o["right"] = best.get(o["key"], 0); w = np.array(o["rows"]); q = np.isin(d[:, 0], w); t = c.log[s].trained[d[q, 1]].astype(bool); o["one"] = int(np.bincount(d[q, 1][t], minlength=1).max()) if t.any() else 0; o["common"] = int((c.log[s].view_all[w] > FEW).sum()); o["rivalright"] = best.get(int(key[o["rival"]]), 0)
            res += out; R = [o for o in out if s and o["score"] > 25]
            print(f"case {n} {'PRACTICE' if s else 'HIDDEN'} step {s or st.h} (k {st.k}): pushed {st.pushed.sum()}, testable {st.testable.sum()}, groups {len(out)}, rows in groups {sum(o['new'] for o in out)}" + (f" | texts taken out {int((~alive).sum())} | score>25: right {sum(o['right'] >= 2 for o in R)} of {len(R)}" if s else ""), f"{time.time() - t0:.0f}s", flush=True)
        json.dump(res, open(f"practice_{'_'.join(sys.argv[1:])}.json", "w")); del c
