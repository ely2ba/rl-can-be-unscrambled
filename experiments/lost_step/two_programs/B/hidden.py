"""the hidden step of one case: evidence, dates, engine, calibrated names. Only the folder of this case, the library and the token table."""
from infer3 import *
import clock, fitcal
def dates(c, g, m, extra=8):
    """likelihood of the four updates of the hidden step for rows with evidence and values, no trained view in the next interval"""
    i = c.info; b, later = i["checkpoint_after"], i["later_checkpoints"][0]; n0 = 4 * (b - m) + 1; w = c.rows; N = np.zeros(V, bool)
    for q in list(range(b + 1, later + 1)) + list(range(max(1, i["checkpoint_before"] - 12), b + 1)):
        if q in c.log: N |= c.log[q].view_trained > 0
    pick = np.flatnonzero((g[w] > 1) & ~N[w]); ns = np.arange(max(1, n0 - extra), n0 + 4 + extra); L, sig, used, ex = clock.date(c, pick, b, later, ns); h = np.searchsorted(ns, np.arange(n0, n0 + 4)); D = {}; info = {}
    for k, r in enumerate(pick): l = L[k][h][::-1]; D[int(w[r])] = l; info[int(w[r])] = (int(ns[L[k].argmax()]), float(L[k].max() - l.max()), float(sig[k]))
    return D, info, n0
def prepare(name, use_dates=True):
    c = Case("case_" + name); m = c.info["missing_step"]; run = c.info["run"]; VT = {s: l.view_trained > 0 for s, l in c.log.items()}; CH = {k: x.astype(int) for k, x in c.changed.items()}; g, kind, i = evidence(VT, CH, m, run); n, N = rate(VT, m); D, info, n0 = dates(c, g, m) if use_dates else ({}, {}, 0); return c, m, run, VT, CH, g, kind, i, n, N, D, info, n0
if __name__ == "__main__":
    name = sys.argv[1]; dated = int(sys.argv[2]); calfile = sys.argv[3]; t0 = time.time(); c, m, run, VT, CH, g, kind, i, n, N, D, info, n0 = prepare(name, bool(dated)); b = i["b"]; ch = CH[b]; pr = CH.get(i["a"], np.zeros(V, int))
    print(f"case {name} {run} step {m} place {i['place']}: rows with evidence (log LR > 1): {int((g > 1).sum())}, strong (> 4): {int((g > 4).sum())}; dated {len(D)}, range n {n0}-{n0 + 3}; {time.time() - t0:.0f} s")
    if D: x = np.array([v[0] for v in info.values()]); d = np.array([v[1] for v in info.values()]); print("  best n of the dated rows:", dict(sorted(Counter(x.tolist()).items()))); print("  rows whose best n outside the step beats it by more than 3:", int((d > 3).sum()))
    R = [r for r in json.load(open(calfile)) if r["only"] == 1 and r["name"][0] == "path" and not fitcal.OWN(r["name"][1])]; w = fitcal.fit(np.array([fitcal.X(r) for r in R]), np.array([r["here"] for r in R], float)); runs = [infer3(g, n, N, D or None, sweeps=1200, burn=300, seed=s) for s in (1, 2, 3)]; E = {}
    for r in runs:
        for e in r["entities"]: E.setdefault(e["e"], []).append(e)
    BY = Counter(ENT.tolist()); out = []
    for e, x in E.items():
        z = dict(max(x, key=lambda y: y["ptext"])); z["p"] = round(sum(y["p"] for y in x) / 3, 3); z["name"] = NAMES[e][1:]; z["repo"] = NAMES[e][0]; z["versions"] = BY[e]; z["kindname"] = lib.kinds[lib.kind[z["text"]]]; z["conf"] = round(float(1 / (1 + np.exp(-np.array(fitcal.X(z)) @ w))), 3) if z["name"][0] == "path" and not fitcal.OWN(z["name"][1]) and z["p"] >= .2 and len(z["tokens"]) >= 2 else None; out.append(z)
    json.dump(dict(case=name, names=out, dates={str(k): [round(float(x), 2) for x in v] for k, v in D.items()}, best={str(k): v for k, v in info.items()}), open(f"hid_{name}.json", "w"), default=float)
    P_ = [z for z in out if z["conf"] is not None and z["conf"] >= .3]; P_.sort(key=lambda z: -z["conf"]); print("path names with confidence >= .3:", len(P_), ">= .8:", sum(z["conf"] >= .8 for z in P_), f"{time.time() - t0:.0f} s")
