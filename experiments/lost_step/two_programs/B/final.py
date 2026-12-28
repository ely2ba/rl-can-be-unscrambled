"""names of a case for review: twins (other paths whose texts hold nearly the same rare tokens) share the confidence; popularity = share of the other logged steps of the run in which a trained response held the path (only for the report)"""
from infer import *
import fitcal
z_ = np.load("hold.npz"); STEPS = z_["steps"]; nfull = np.diff(AT); BIG = nfull >= 3; HT = np.stack([np.unpackbits(x)[:NL] for x in z_["trained"]]).astype(bool); BYE = defaultdict(list)
for i in np.flatnonzero(BIG): BYE[ENT[i]].append(i)
def popular(e, run): q = STEPS[:, 0] == (1 if run == "mean" else 2); return float(HT[q][:, BYE[e]].any(1).mean()) if BYE[e] else 0.
def table(name):
    z = json.load(open(f"hid_{name}.json")); N = z["names"]; P_ = [e for e in N if e["name"][0] == "path"]; full = {e["e"]: set(lib.tokens(e["text"]).tolist()) for e in N}; out = []
    for e in P_:
        if e["conf"] is None or e["conf"] < .2: continue
        tw = [f for f in P_ if f["e"] != e["e"] and f["p"] >= .03 and len(full[e["e"]] & full[f["e"]]) >= .7 * len(full[e["e"]] | full[f["e"]]) and len(set(e["tokens"]) & set(f["tokens"])) >= .7 * len(e["tokens"])]
        s = sum(f["p"] for f in tw); share = min(1., e["p"] * max(1., 1. / max(1e-6, e["p"] + s))); out.append(dict(e, twins=[(f["name"][1], f["p"]) for f in tw], share=round(share, 2), final=round(min(.97, e["conf"] * (share if tw else 1.)), 2)))
    return sorted(out, key=lambda e: -e["final"]), z
if __name__ == "__main__":
    name = sys.argv[1]; lo = float(sys.argv[2]); run = json.load(open(f"{ROOT}/case_{name}/case.json"))["run"]; T, z = table(name); q = [e for e in T if e["final"] >= lo]; pop = [popular(e["e"], run) for e in q]; print(name, run, "names", len(q), "sure", sum(e["final"] >= .8 for e in q), "| mean popularity of the sure ones", round(float(np.mean([p for p, e in zip(pop, q) if e["final"] >= .8])), 3))
    for e, p in zip(q, pop): print(f"{e['final']:.2f} pop{p:.2f} p{e['p']:.2f} u{e['update']}({e['pupdate']:.1f}) {e['fit'][0]}/{e['fit'][1]} n{e['n']} s{e['top']}/{e['full']} {lib.repositories[e['repo']] if e['repo'] >= 0 else '?'} {e['name'][1].replace('/testbed/', '')[-58:]} {lib.texts[e['text']][2]} {e['kindname']}" + (f" TWINS {[(t[0].replace('/testbed/', '')[-40:], t[1]) for t in e['twins']]}" if e["twins"] else "") + " | " + " ".join(repr(TOKEN[t])[1:-1] for t in e["tokens"][:8]))
