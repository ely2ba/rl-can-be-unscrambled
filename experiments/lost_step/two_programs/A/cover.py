"""Truth for practice: for every logged step in my eight folders, which library texts have ALL their rare tokens in view of ONE response (tokens in view of more than 12 responses count as unknown = not against it).
Per step: text, number of tokens held by at most 12 responses, covered by a trained response (1) or only by an untrained one (0)."""
import time; t0 = time.time()
from load import *
import json, os
lib = Library(); at, tok = lib.at.astype(np.int64), lib.tok; n = np.diff(at); own = np.repeat(np.arange(len(n)), n); done = {}; out = {}
for name in ("01", "06", "07", "08", "09", "12", "13", "16"):
    info = json.load(open(f"{ROOT}/case_{name}/case.json"))
    for s in info["logs"]:
        key = f"{info['run']}_{s:03d}"
        if key in done: continue
        done[key] = 1; L = Log(f"{ROOT}/case_{name}/log_{s:03d}.npz"); va = L.view_all; absent = va == 0; few = (va > 0) & (va <= FEW)
        bad = np.add.reduceat(np.r_[absent[tok].astype(np.int32), 0], at[:-1]) > 0; cand = np.flatnonzero(~bad & (n > 0))
        # pairs sorted by token: start and length per token
        P = L.view_pairs; o = np.argsort(P[:, 0], kind="stable"); P = P[o]; st = np.searchsorted(P[:, 0], np.arange(V + 1)); keep = np.zeros(len(n), bool); keep[cand] = True; e = keep[own] & few[tok]; ti, tw = own[e], tok[e]; k = st[tw + 1] - st[tw]
        idx = np.repeat(st[tw], k) + (np.arange(k.sum()) - np.repeat(np.cumsum(k) - k, k)); who = P[idx, 1]; T = np.repeat(ti, k); key2 = T.astype(np.int64) * 512 + who; u, c = np.unique(key2, return_counts=True); tx, rs = u // 512, u % 512
        nf = np.bincount(ti, minlength=len(n)); full_ = c == nf[tx]; tr = L.trained[rs].astype(bool); good = np.zeros(len(n), np.int16); np.add.at(good, tx[full_ & tr], 1); anyc = np.zeros(len(n), bool); anyc[tx[full_]] = True
        sel = np.flatnonzero(anyc | (keep & (nf == 0))); out[key] = np.stack([sel, nf[sel], good[sel], anyc[sel]], 1).astype(np.int32)
        print(key, "candidates", len(cand), "covered", int(anyc.sum()), "by trained", int((good > 0).sum()), "with 5+ tokens", int(((good > 0) & (nf >= 5)).sum()), f"{time.time() - t0:.0f}s", flush=True)
np.savez_compressed("cover.npz", **out); print("done", os.path.getsize("cover.npz") // 1024, "KB")
