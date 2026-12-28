"""likelihood ratio (in view in step s : not) from ch (numbers changed in the interval of s), pr (interval before), k = steps from the last other trained view to the checkpoint before (10 = none in ten steps). Tokens without another view inside the interval.
late steps (place 9, 10): also from ch and nx (next interval), j = steps from the last other view to the checkpoint after, tokens without a view in the next interval."""
from base import *
z = np.load("cache.npz"); HID = {"mean": [30, 50, 79, 141, 186], "maxrl": [5, 49, 72, 100]}
def loadrun(run):
    st = z[run + "_steps"].tolist(); VT = {s: np.unpackbits(x)[:V].astype(bool) for s, x in zip(st, z[run + "_view"])}; CH = {int(k): x.astype(int) for k, x in zip(z[run + "_cp"], z[run + "_changed"])}; CH[0] = np.zeros(V, int); return VT, CH
ED = np.array([1, 2, 3, 5, 9, 17, 33, 65, 129]); bin_ = lambda x: np.digitize(x, ED)
if __name__ == "__main__":
    res = {}
    for run in ("mean", "maxrl"):
        VT, CH = loadrun(run); hid = HID[run]; last = max(CH); H = {w: np.zeros((11, 10, 10)) for w in ("in", "bg")}; J = {(p, w): np.zeros((11, 10, 10)) for p in (9, 10) for w in ("in", "bg")}; norm = np.arange(V) < SPECIAL
        for b in range(10, last + 1, 10):
            a = b - 10; need = [q for q in range(max(1, a - 9), b + 1)]; miss = [q for q in need if q not in VT]
            if any(q not in hid for q in miss) or len(miss) > 2: continue
            ins = [q for q in range(a + 1, b + 1) if q in VT]; pre = [q for q in range(max(1, a - 9), a + 1) if q in VT]; cnt = sum(VT[q].astype(np.int16) for q in ins); lp = np.full(V, -99)
            for q in pre: lp[VT[q]] = q
            k = np.clip(a - lp, 0, 10); clean = not any(a < q <= b or a - 3 <= q <= a for q in hid)
            if clean: q = norm & (cnt == 0); np.add.at(H["bg"], (k[q], bin_(CH[b][q]), bin_(CH[a][q])), 1)
            for s in ins:
                q = norm & (cnt == 1) & VT[s]; np.add.at(H["in"], (k[q], bin_(CH[b][q]), bin_(CH[a][q])), 1)
            nxt = [q for q in range(b + 1, b + 11)]
            if b + 10 in CH and all(q in VT or q in hid for q in nxt) and sum(q not in VT for q in nxt) <= 1:
                N = np.zeros(V, bool); 
                for q in nxt:
                    if q in VT: N |= VT[q]
                hn = any(q in hid for q in nxt)
                for p in (9, 10):
                    s = a + p
                    if s not in VT: continue
                    li = np.full(V, -99)
                    for q in pre + ins:
                        if q != s and q <= b: li[VT[q]] = np.maximum(li[VT[q]], q)
                    j = np.clip(b - li, 0, 10); ok = norm & ~N; pp = np.maximum(CH[a], CH[b]) if False else CH[b]
                    q = ok & VT[s]; np.add.at(J[(p, "in")], (j[q], bin_(CH[b + 10][q]), bin_(CH[b][q])), 1)
                    if not hn and clean: q = ok & ~VT[s]; np.add.at(J[(p, "bg")], (j[q], bin_(CH[b + 10][q]), bin_(CH[b][q])), 1)
            print(run, a + 1, b, "missing", miss, "clean", clean, "late", b + 10 in CH and all(q in VT or q in hid for q in nxt), flush=True)
        for w in H: res[f"{run}_{w}"] = H[w]
        for (p, w), x in J.items(): res[f"{run}_late{p}_{w}"] = x
        for kk in (10, 8, 5, 3, 1, 0):
            i, g = H["in"][kk], H["bg"][kk]; print(f" {run} k {kk}: in view {int(i.sum())} background {int(g.sum())}"); 
            t = np.subtract.outer(np.arange(10), np.arange(10)); print("    ch bin - pr bin: share in view | background:", " ".join(f"{d}: {i[t == d].sum() / max(1, i.sum()):.3f}|{g[t == d].sum() / max(1, g.sum()):.4f}" for d in range(-6, 8)))
    np.savez_compressed("calib.npz", **res)
