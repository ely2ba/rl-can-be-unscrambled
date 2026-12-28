"""All constants for v4 and v5, from the twins only -> out/constants.json. For every variant of the table the factor is taken from the twins in the same variant. Also the control with never-trained responses."""
import json, sys, time; sys.path.insert(0, "/tmp/claude-0/s/625040582971/scratchpad/plan87/weights/code")
from blind import *
T = {}; C = {}; runs = ("v7", "v8"); say = lambda *a: print(time.strftime("%H:%M:%S"), *a, flush=True); ALL = np.full(64, W.sum() / 64)
VARIANTS = {"main": {}, "strongest direction alone, sign from the fines": dict(k=1, passes=1), "eight directions": dict(k=8), "layers 56-59": dict(columns=slice(0, 256)), "layers 62-77": dict(columns=slice(256, 512)), "all 64 responses alike": dict(w=ALL)}


def make(run, rounds, s0, how, cache={}):
    how = dict(how); key = (run, str(how.get("columns")), "w" in how)
    if key not in cache: cache.clear(); cache[key] = Data(run, columns=how.get("columns", slice(None)), w=how.get("w"))
    d = cache[key]; how.pop("columns", None); how.pop("w", None); return Blind(d, rounds or range(1, d.last + 1), s0, **how)


def untrained(p, f):
    """control: what the change says about the 50 responses of a round that were never drawn, once the pushes of the 14 trained ones are taken out: gap of the flagged as if every one had been drawn once in the first update. Must be 0 -> gap, error"""
    d = p.d; z = np.load(O + f"P_{d.run}_{d.run}.npz"); off = np.flatnonzero(d.w == 0); X = d.centre(d.flag) / p.sd; N = B = 0.; k = p.k * f
    for r in p.rounds: K = z[f"K_{r}"][0, :, 0].astype(float); P = z[f"P_{r}"][0].astype(float) @ p.side[r]; H_ = K[np.ix_(off, d.on)] @ np.linalg.inv(K[np.ix_(d.on, d.on)]); e = P[off] - H_ @ P[d.on]; R = K[np.ix_(off, off)] - H_ @ K[np.ix_(d.on, off)]; x = X[64 * (r - 1) + off]; B += k * x @ e; N += k * k * x @ R @ x
    return B / N, N ** -.5


if __name__ == "__main__":
    s0 = lambda d, rounds: 1 / np.mean(1 / np.sqrt(np.bincount(d.g, d.centre(d.log()["win"] * 2) ** 2)[np.unique(d.g[np.isin(np.arange(d.n) // 64 + 1, rounds)])] / 7)); D = {r: Data(r) for r in runs}; A = {r: D[r].log()["advantage"] for r in runs}; every = {r: list(range(1, D[r].last + 1)) for r in runs}
    C["s0"] = {r: s0(D[r], every[r]) for r in runs}; S = C["spread"] = float(np.mean(list(C["s0"].values()))); C["factor"], C["error"] = {}, {}
    for v, how in VARIANTS.items(): C["factor"][v] = {r: factor_of(make(r, None, S, how), A[r]) for r in runs}; say(v, "factor", {r: round(x, 3) for r, x in C["factor"][v].items()})
    C["left"] = []
    for m in range(10): keep = {r: [x for i, x in enumerate(every[r]) if i % 10 != m] for r in runs}; s = float(np.mean([s0(D[r], keep[r]) for r in runs])); C["left"].append(dict(spread=s, factor=float(np.mean([factor_of(Blind(D[r], keep[r], s), A[r]) for r in runs]))))
    say("tenths left out: spread", [round(x["spread"], 3) for x in C["left"]], "factor", [round(x["factor"], 3) for x in C["left"]])
    f = float(np.mean(list(C["factor"]["main"].values())))
    for r in runs:
        p = Blind(D[r], every[r], S); u, e = untrained(p, f); u, e = [gap([p], [f])[0][0], u], [gap([p], [f])[1][0, 0] ** .5, e]; F = D[r].centre(D[r].flag); R = D[r].log()["reward"]; say(r, f"never-trained responses beside the trained ones: trained {u[0]:+.2f} ({e[0]:.2f}), never trained {u[1]:+.2f} ({e[1]:.2f}) | total reward with the fines: read {gap([p], [f], total=True)[0][0]:+.2f}, log {F @ R / (F @ F):+.2f}")
    json.dump(C, open(H + "out/constants.json", "w"), indent=1); say("stored; factor", round(f, 3), "spread", round(S, 3))
