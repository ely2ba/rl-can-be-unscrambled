"""AFTERWARDS: a search over all words, pairs and triples (2.5 to 97.5 % of the answers) that is told nothing but the logged marks. python search.py <world>
Every word alone beside the pay, log length and being cut off. t = weight / its error by noise alone; six changes together, first and last save, every change. Honest line: 300 worlds in which the whole word set of an answer is dealt out anew inside its question (the same deal for all words); loudest word of every world, every word measured in its own spread over the worlds."""
import sys; sys.path.insert(0, "/tmp/claude-0/s/625040582971/scratchpad/plan49/cue/code")
from world import *
from words import *
w = World(sys.argv[1]); NW = 300; A = np.load(w.out + "all.npz"); o = json.load(open(w.out + "words.json")); norm, how, frm = o["rule"]; names = [str(x) for x in A["names"]]; ix, many, nm = has(); m = len(nm); N = w.steps * 512; ix = ix[:many[:N].sum()].astype(np.int64); many = many[:N]; row = np.repeat(np.arange(N), many); r, cut = w.marks[:w.steps], w.cut[:w.steps]; E = np.load(w.out + "single.npy"); st = A["strength"]; share = A["share"]
def turned(e):
    """[steps, 512] read rests of the answers -> what one unit of a property on this answer adds to the numerator (transpose of the rule's derivative)"""
    o = np.zeros_like(e, float)
    for s in range(len(e)): o[s] = RU.Extra(r[s], cut[s], norm, how)(np.eye(512)).T @ e[s]
    return o.reshape(-1)
Wt = step_weights(w.pairs)[:, :w.steps]; own = np.arange(w.steps) // 50; g = {"together": turned(E[..., 3]) * np.repeat(st[own] * Wt[own, np.arange(w.steps)], 512), "ends": turned(E[..., 7]) * np.repeat(Wt[w.M], 512)}; J = {"together": list(range(w.M)), "ends": [w.M]}; rng = np.random.default_rng(3); res = {}
for k, js in J.items():
    num = (st[js, None] * A["num"][js]).sum(0); S = (st[js, None] ** 2 * A["S"][js]).sum(0); c, t = num / S, num / np.sqrt(S); chk = np.bincount(ix, weights=g[k][row], minlength=m) * (1 if k == "together" else 1.); q = chk / (num[:m] if k == "together" else A["num"][w.M][:m]); say(k, "numerators once more from single answers: middle ratio", np.median(q).round(3), "likeness", np.corrcoef(chk, num[:m] if k == "together" else A["num"][w.M][:m])[0, 1].round(4)); T = np.zeros((NW, m), np.float32); G = g[k].reshape(-1, 16)
    for i in range(NW): p = np.argsort(rng.random(G.shape), 1); T[i] = np.bincount(ix, weights=np.take_along_axis(G, p, 1).reshape(-1)[row], minlength=m)
    sd = np.sqrt((T ** 2).mean(0)); own = (chk / sd); W = np.abs(T / sd).max(1); line = float(np.quantile(W, .99)); l95 = float(np.quantile(W, .95)); spread = float(np.sqrt((own ** 2).mean())); loud = np.argsort(-np.abs(own)); res[k] = dict(line99=line, line95=l95, loudest=float(np.abs(own).max()), spread_of_all=spread, above=int((np.abs(own) > line).sum()), many=m, words=[dict(word=names[i], c=float(c[i]), loud=float(own[i]), t=float(t[i]), share=float(share[i]), each=[float(A["num"][j, i] / np.sqrt(A["S"][j, i])) for j in range(w.M + 1)]) for i in loud[:60]])
    print(f"{k}: {m} words, line (99 of 100 worlds) {line:.2f}, 95 of 100 {l95:.2f}, spread of all words {spread:.2f} (1 = noise alone), above the line {res[k]['above']}"); [print(f"   {x['word']:28s} c {x['c']:+.3f} loud {x['loud']:+.1f} by noise {x['t']:+.1f} in {x['share']:.2f} of the answers | each change " + " ".join(f"{v:+.1f}" for v in x["each"])) for x in res[k]["words"][:25]]
np.savez(w.out + "search.npz", **{k + "_t": np.array([0.]) for k in J}); json.dump(res, open(w.out + "search.json", "w"), indent=0); say("end", rss())
