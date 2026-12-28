"""known rows of the hidden interval: log likelihood of their stored numbers, summed at the known step (best of its four updates), if the counter runs on, if it began again at the checkpoint after (1, 2), or at the checkpoint before (counter 40 at the save)"""
from clock import *
for name in sys.argv[1:]:
    c = Case("case_" + name); i = c.info; a, b, m = i["checkpoint_before"], i["checkpoint_after"], i["missing_step"]; later = i["later_checkpoints"][0]; ns = np.arange(1, 41); w = c.rows; VT = {s: c.log[s].view_trained > 0 for s in c.log}; ins = [s for s in range(a + 1, b + 1) if s in c.log]; near = [s for s in range(max(1, a - 9), a + 1) if s in c.log]; nxt = [s for s in range(b + 1, b + 11) if s in c.log]
    cnt = sum(VT[s][w].astype(int) for s in ins); pre = sum(VT[s][w].astype(int) for s in near) if near else np.zeros(len(w), int); post = sum(VT[s][w].astype(int) for s in nxt); step = np.zeros(len(w), int)
    for s in ins: step[VT[s][w]] = s
    known = np.flatnonzero((cnt == 1) & (pre == 0) & (post == 0) & (c.changed[b][w] >= 5) & (step >= b - 5)); known = np.sort(np.random.default_rng(0).permutation(known)[:70]); tr = step[known]; res = {}
    for nm, kw in (("runs on", {}), ("again at the checkpoint after, 1", dict(restart=1)), ("again after, 2", dict(restart=2)), ("again at the checkpoint before", dict(count=40))):
        L, sig, used, ex = date(c, known, b, later, ns, **kw); res[nm] = sum(L[k][4 * (b - s):4 * (b - s) + 4].max() for k, s in enumerate(tr))
    print(name, i["run"], "checkpoints", a, b, "rows", len(known), {k: round(float(v - res["runs on"])) for k, v in res.items()}, flush=True); del c
