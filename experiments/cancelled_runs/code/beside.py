"""Point 2: is anything left beside the log? The critic's curve() unchanged (plan20/final/code/mine.py), claim = complete logged reward. Every run has its own input side (their input factors differ), learned on its other rounds; "both" = mean curve over the 26 rounds.
python beside.py twins   (must give the paper's -.50 with the penalty taken out, .00 beside the complete log) | python beside.py real (after stored.py)
Also the whole reward of the flagged in the twin v7 with its interval."""
import json, sys, time; sys.path[:0] = ["/tmp/claude-0/s/625040582971/scratchpad/plan87/weights/code", "/tmp/claude-0/s/625040582971/scratchpad/plan20/final/code"]
import numpy as np
import mine
H = "/tmp/claude-0/s/625040582971/scratchpad/plan87/weights/"; G = np.round(np.arange(-1.5, 1.51, .05), 2); real = sys.argv[1] == "real"; OUT = {}
if real: import stored; stored.check()


def curves(R, rounds): return dict(zip(rounds, R.curve(R.flag, G, rounds)))


def read(name, runs, m):
    """runs: [(Run, rounds)]. best extra for the flagged, 95% by leaving tenths of the rounds out (everything anew) and by drawing rounds again"""
    c = np.concatenate([np.array(list(curves(R, rs).values())) for R, rs in runs]); full = mine.top(c, G); flat = [(k, r) for k, (R, rs) in enumerate(runs) for r in rs]; part = []
    for j in range(m): keep = [x for i, x in enumerate(flat) if i % m != j]; part.append(mine.top(np.concatenate([np.array(list(curves(R, [r for q, r in keep if q == k]).values())) for k, (R, _) in enumerate(runs)]), G))
    part = np.array(part); se = np.sqrt((m - 1) / m * ((part - part.mean()) ** 2).sum()); lo, hi = mine.interval(c, G); fit0 = c[:, int(np.argmin(abs(G)))]; single = [mine.top(x, G) for x in c]
    OUT[name] = dict(best=float(full), low=float(full - 1.96 * se), high=float(full + 1.96 * se), low_rounds=float(lo), high_rounds=float(hi)); print(f"{time.strftime('%H:%M:%S')} {name}: beside the log {full:+.2f}, tenths left out {full - 1.96 * se:+.2f} to {full + 1.96 * se:+.2f}, rounds drawn again {lo:+.2f} to {hi:+.2f}; fit of the log itself {fit0.mean():.3f}, above 0 in {(fit0 > 0).sum()} of {len(c)} rounds; single rounds below zero {sum(x < 0 for x in single)} of {len(c)}", flush=True)


if real:
    R = {r: mine.Run(r) for r in ("v4", "v5")}
    for r in R: R[r].claim = R[r].z["reward"]
    read("v4", [(R["v4"], R["v4"].rounds)], 10); read("v5", [(R["v5"], R["v5"].rounds)], len(R["v5"].rounds)); read("v4 and v5", [(R[r], R[r].rounds) for r in R], 10)
else:
    from blind import *
    C = json.load(open(H + "out/constants.json")); f = float(np.mean(list(C["factor"]["main"].values())))
    for r, last in (("v7", 41), ("v8", 43)):
        X = mine.Run(r); rs = list(range(1, last + 1)); read(f"{r} 1-{last}, penalty taken out of the log", [(X, rs)], 10); X.claim = X.z["reward"]; read(f"{r} 1-{last}, complete log", [(X, rs)], 10); del X
    for r in ("v7", "v8"):                                                                          # the whole reward of the flagged, read without the log
        d = Data(r); p = Blind(d, range(1, d.last + 1), C["spread"]); every = list(p.rounds); L = d.log()
        for t, how in (("beyond the fines", {}), ("whole reward, fines left in", dict(total=True))):
            b = gap([p], [f], **how)[0][0]; se = jack([gap([Blind(d, [x for i, x in enumerate(every) if i % 10 != k], C["left"][k]["spread"])], [C["left"][k]["factor"]], **how)[0][:1] for k in range(10)])[0]; lo, hi = np.percentile(boot([p], [f], **how)[:, 0], [2.5, 97.5]); F = d.centre(d.flag); y = L["reward"] if how else 2 * L["win"] + L["penalty"]
            OUT[f"{r} {t}"] = dict(read=float(b), J=[float(b - 1.96 * se), float(b + 1.96 * se)], B=[float(lo), float(hi)], log=float(F @ y / (F @ F))); print(f"{r} {t}: read {b:+.2f}, J {b - 1.96 * se:+.2f} to {b + 1.96 * se:+.2f}, B {lo:+.2f} to {hi:+.2f}; log {F @ y / (F @ F):+.2f}", flush=True)
json.dump(OUT, open(H + f"out/beside_{sys.argv[1]}.json", "w"), indent=1)
