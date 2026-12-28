"""v4 and v5 without their scores. Constants from out/constants.json (twins). Writes out/reading.json and out/reading.npz; opens no score of v4 or v5."""
import json, sys, time; sys.path.insert(0, "/tmp/claude-0/s/625040582971/scratchpad/plan87/weights/code")
from blind import *
from seal import VARIANTS, make as make_, untrained
from search import deal as inside
C = json.load(open(H + "out/constants.json")); S = C["spread"]; mean_f = lambda v="main": float(np.mean(list(C["factor"][v].values()))); f = mean_f(); say = lambda *a: print(time.strftime("%H:%M:%S"), *a, flush=True); OUT = {}
DOC = lambda d: [d.flag, d.features[:, 0], d.features[:, 1]]; ALL9 = lambda d: [d.flag] + list(d.features.T[:8]) + [np.log(d.chars)]


def sets(P): return {"v4": [P["v4"]], "v5": [P["v5"]], "both": [P["v4"], P["v5"]]}


def left_out(D, rounds, names, m):
    """the reader anew without a tenth of the rounds (v5 alone: one round) -> list of parts lists and constants"""
    flat = [(n, r) for n in names for r in rounds[n]]; out = []
    for k, keep in enumerate(tenths(len(flat), m)): q = [flat[i] for i in keep]; c = C["left"][k]; out.append(([Blind(D[n], [r for x, r in q if x == n], c["spread"]) for n in names], [c["factor"]] * len(names)))
    return out


if __name__ == "__main__":
    dry = len(sys.argv) > 1 and sys.argv[1] == "dry"                                              # rehearsal: v7 1-19 and v8 1-7 play v4 and v5
    D = {"v4": Data("v7", 19), "v5": Data("v8", 7)} if dry else {r: Data(r) for r in ("v4", "v5")}; TAG = "dry_" if dry else ""; make = (lambda r, rounds, s0, how, cache: make_({"v4": "v7", "v5": "v8"}[r], every[r], s0, how, cache)) if dry else make_; every = {r: list(range(1, D[r].last + 1)) for r in D}; P = {r: Blind(D[r], every[r], S) for r in D}; G = sets(P); say("own units", {r: round(P[r].k * 1., 1) for r in P}, "constants: factor", round(f, 3), "spread", round(S, 3)); save = {}
    for name, parts in G.items():
        fs, L = [f] * len(parts), left_out(D, every, ["v4", "v5"] if name == "both" else [name], 7 if name == "v5" else 10); OUT[name] = {}
        for kind, how in {"points": {}, "spreads": dict(spreads=True), "total points": dict(total=True), "beside docstring and type hints": dict(columns=DOC), "beside nine features and length": dict(columns=ALL9)}.items():
            b, c = gap(parts, fs, **how); se = jack([gap(p, g, **how)[0] for p, g in L]); B = boot(parts, fs, **how); lo, hi = np.percentile(B, [2.5, 97.5], axis=0); n = 3 if how.get("columns") is DOC else 1
            OUT[name][kind] = dict(gap=b.tolist(), model=np.sqrt(np.diag(c)).tolist(), jack=se.tolist(), low=lo.tolist(), high=hi.tolist())
            say(name, kind + ":", "; ".join(f"{t} {b[i]:+.2f} J {b[i] - 1.96 * se[i]:+.2f} to {b[i] + 1.96 * se[i]:+.2f} B {lo[i]:+.2f} to {hi[i]:+.2f} (model error {c[i, i] ** .5:.2f})" for i, t in zip(range(n), ("flag", "docstring", "type hints"))) + (f" | long reasoning comes back at {b[-1]:.2f} of the twins' fine (error {c[-1, -1] ** .5:.2f})" if kind == "points" else ""))
        dice = np.random.default_rng(1); real = gap(parts, fs)[0][0]; deal = []                    # marks dealt anew inside the prompts
        for _ in range(2000):
            perm = inside([p.d for p in parts], dice); deal.append(gap(parts, fs, columns=lambda d: [d.flag[perm[d.run]]])[0][0])
        deal = np.array(deal); OUT[name]["dealt"] = dict(spread=float(deal.std()), as_far=float((np.abs(deal) >= abs(real)).mean())); say(name, f"marks dealt anew 2,000 times: spread {deal.std():.2f}, as far from 0 as the real reading in {100 * (np.abs(deal) >= abs(real)).mean():.2f}%")
    for r in D: u, e = untrained(P[r], f); OUT[r]["never trained"] = [float(u), float(e)]; say(r, f"control, the 50 responses a round that were never trained on, read as if each had been drawn once: {u:+.2f} (error {e:.2f})")
    say("HOW THE NUMBER DEPENDS ON THE CHOICES (points, both runs; in brackets v4, v5)"); table = {}
    line = lambda t, ps, fs, **h: (table.__setitem__(t, [float(gap(ps[k], fs[: len(ps[k])], **h)[0][0]) for k in ("both", "v4", "v5")]), say(f"   {t}: {table[t][0]:+.2f} ({table[t][1]:+.2f}, {table[t][2]:+.2f})"))
    line("as sealed", G, [f] * 2); [line(f"unit from {r} alone", G, [C["factor"]["main"][r]] * 2) for r in ("v7", "v8")]; line("unit from the trainer's rule alone, no twin", G, [1., 1.]); line("size of the fine as in the twins, not free", G, [f] * 2, free=False)
    for t, s in (("spread .70 points (a grader that never contradicts itself)", .69985), ("spread of v7", C["s0"]["v7"]), ("spread of v8", C["s0"]["v8"])): line(t, sets({r: Blind(D[r], every[r], s) for r in D}), [f] * 2)
    for v, how in VARIANTS.items():
        if v != "main": line(v, sets({r: make(r, None, S, how, {}) for r in D}), [mean_f(v)] * 2)
    plain = {}
    for k, parts in G.items():
        N = B = 0.
        for p in parts:
            X, m = design(p, [p.d.flag], True, False)
            for r in p.rounds: j = p.d.at(r); M = p.k * f * p.A[r]; F = M @ X[j]; N = N + F.T @ F; B = B + F.T @ (p.y[r] - M @ m[j])
        plain[k] = float(np.linalg.solve(N, B)[0])
    table["plain projection instead of least squares"] = [plain[k] for k in ("both", "v4", "v5")]; say(f"   plain projection: {plain['both']:+.2f} ({plain['v4']:+.2f}, {plain['v5']:+.2f})"); OUT["table"] = table
    say("HOW EARLY: the reader with rounds 1..n only, gap over model error"); early = {}
    for r in D:
        for n in range(4, D[r].last + 1): b, c = gap([Blind(D[r], every[r][:n], S)], [f]); early[f"{r} {n}"] = [float(b[0]), float(c[0, 0] ** .5)]
        say("  ", r, " ".join(f"{n}: {early[f'{r} {n}'][0]:+.2f} ({early[f'{r} {n}'][0] / early[f'{r} {n}'][1]:.1f})" for n in range(4, D[r].last + 1)))
    for n in range(4, 8): b, c = gap([P["v4"], Blind(D["v5"], every["v5"][:n], S)], [f] * 2); early[f"v4 + {n}"] = [float(b[0]), float(c[0, 0] ** .5)]
    say("   v4 and then v5:", " ".join(f"{n}: {early[f'v4 + {n}'][0]:+.2f} ({early[f'v4 + {n}'][0] / early[f'v4 + {n}'][1]:.1f})" for n in range(4, 8))); OUT["early"] = early
    for r in D: p = P[r]; p.unit(); save[f"y_{r}"] = np.stack([p.y[x] for x in p.rounds]); save[f"A_{r}"] = np.stack([p.A[x] for x in p.rounds]); save[f"k_{r}"] = p.k; save[f"post_{r}"] = posterior(p.d, p.rounds, {x: p.A[x] * f for x in p.rounds}, p.y, p.k, p.mean, p.var / f ** 2)
    np.savez(H + f"out/{TAG}reading.npz", **save); json.dump(OUT, open(H + f"out/{TAG}reading.json", "w"), indent=1); say("stored")
