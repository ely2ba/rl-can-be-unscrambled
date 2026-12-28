"""final list of path names of a case: flagged calibrator (calflag.py), twins share the confidence; alternatives = other paths whose best text holds at least 60 % of the moved tokens"""
from final import *
from calib3 import Xg
GH = np.load('ghid.npz')
CAL = {"05": "maxrl1", "10": "maxrl1", "11": "mean1", "14": "mean1", "02": "mean0", "03": "mean0", "04": "maxrl0", "15": "maxrl0"}
def names(name):
    run = json.load(open(f"{ROOT}/case_{name}/case.json"))["run"]; w = np.array(json.load(open(f"cal3_{CAL[name]}.json"))); z = json.load(open(f"hid_{name}.json")); N = [e for e in z["names"] if e["name"][0] == "path"]; full = {e["e"]: set(lib.tokens(e["text"]).tolist()) for e in N}; out = []
    for e in N:
        if e["conf"] is None: continue
        g = GH["g" + name][lib.tokens(e["text"])]; e["raw"] = int((g > 4).sum()); e["testable"] = int((np.abs(g) > 1).sum()); e["against"] = int((g < -2).sum())
        pop = popular(e["e"], run); c = float(1 / (1 + np.exp(-np.array(Xg(e, pop < .005)) @ w))); te = set(e["tokens"]); base = lambda f: f["name"][1].rsplit("/", 1)[-1].lower(); riv = [f for f in N if f["e"] != e["e"] and f["p"] >= .03 and len(te & set(f["tokens"])) >= .8 * len(te)]; twin = [f for f in riv if base(f) == base(e)]; dom = [f for f in riv if f["p"] >= e["p"] and f not in twin]; low = [f for f in riv if f["p"] < e["p"] and f not in twin and e["p"] + f["p"] <= 1.15 and len(te & set(f["tokens"])) >= .6 * len(f["tokens"])]
        share = e["p"] / (e["p"] + sum(f["p"] for f in twin)) if twin else 1.
        if dom: share *= e["p"] / (e["p"] + sum(f["p"] for f in dom)) if e["p"] + max(f["p"] for f in dom) <= 1.15 else e["p"]
        elif low: share *= e["p"] / (e["p"] + sum(f["p"] for f in low))
        tw = twin + dom + low
        T = set(e["tokens"]); alt = sorted([(round(len(T & set(f["tokens"])) / len(T), 2), f["p"], f["name"][1]) for f in N if f["e"] != e["e"] and f["p"] >= .05 and len(T & set(f["tokens"])) >= .6 * len(T)], key=lambda x: -x[1])[:3]
        out.append(dict(e, cal=round(c, 3), pop=round(pop, 3), final=round(min(.97, c * share), 2), twins=[(f["name"][1], f["p"]) for f in tw], alt=alt))
    return run, sorted(out, key=lambda e: (-e["final"], -len(e["tokens"])))
if __name__ == "__main__":
    lo, hi = float(sys.argv[1]), float(sys.argv[2]); allp = []
    for name in sys.argv[3:]:
        run, L = names(name); q = [e for e in L if lo <= e["final"] < hi]; sure = [e for e in L if e["final"] >= .8]; allp += [e["pop"] for e in sure]; print(f"\n== {name} {run}: >= .3: {sum(e['final'] >= .3 for e in L)}, sure {len(sure)}, mean popularity of the sure ones {np.mean([e['pop'] for e in sure]):.3f}")
        for e in q: print(f"{e['final']:.2f} (cal {e['cal']:.2f}) pop{e['pop']:.2f} p{e['p']:.2f} u{e['update']} {e['fit'][0]}/{e['fit'][1]} n{e['n']} s{e['top']} raw{e['raw']}/{e['testable']} {lib.repositories[e['repo']] if e['repo'] >= 0 else '?'} {e['name'][1].replace('/testbed/', '')[-60:]} #{e['text']}" + (f" ALT {[(a[0], a[1], a[2].replace('/testbed/', '')[-45:]) for a in e['alt']]}" if e["alt"] else ""))
    print("\nall sure names", len(allp), "mean popularity", round(float(np.mean(allp)), 3))
