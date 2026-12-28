"""evidence of the hidden step per token, stored once per case (small)"""
from hidden import *
out = {}
for name in ("02", "03", "04", "05", "10", "11", "14", "15"):
    c, m, run, VT, CH, g, kind, i, n, N, D, info, n0 = prepare(name, False); out["g" + name] = g.astype(np.float16); del c, VT, CH
np.savez_compressed("ghid.npz", **out); print(os.path.getsize("ghid.npz"))
