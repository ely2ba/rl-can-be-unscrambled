"""is the calibrated confidence right for rare and for popular paths alike? popularity = share of the other logged steps of the run where a trained response held the path"""
import json, sys, numpy as np, fitcal, final
from final import *
memo = {}
def pop(e, run, s):
    k = (e, run)
    if k not in memo: memo[k] = HT[:, BYE[e]].any(1) if BYE[e] else np.zeros(len(STEPS), bool)
    q = (STEPS[:, 0] == (1 if run == "mean" else 2)) & ~((STEPS[:, 1] == s)); return float(memo[k][q].mean())
for f in (sys.argv[1:] if __name__ == "__main__" else []):
    R = [r for r in json.load(open(f)) if r["only"] == 1 and r["name"][0] == "path" and not fitcal.OWN(r["name"][1])]; q, y, w = fitcal.cv(R, "here"); p = np.array([pop(r["e"], r["run"], r["step"]) for r in R]); print(f, "sure names", int((q >= .8).sum()), "right", y[q >= .8].mean().round(3), "mean popularity", p[q >= .8].mean().round(3))
    for a, b in ((.3, .5), (.5, .8), (.8, .9), (.9, .95), (.95, 1.01)):
        print(f"  stated {a}-{min(1, b)}: " + " | ".join(f"pop {l}-{h}: {int(k.sum())} right {y[k].mean():.2f} (stated {q[k].mean():.2f})" for l, h in ((0, .005), (.005, .02), (.02, .05), (.05, .15), (.15, .4), (.4, 1.01)) for k in [(q >= a) & (q < b) & (p >= l) & (p < h)] if k.any()))
