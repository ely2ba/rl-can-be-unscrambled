"""Repair-30B, second program, before beside_grid.py: the scale of the calculated penalties. If the claimed reward itself were laid in
with the strengths of gains.py, as how much of one success would it be read? Every calculated size is divided by this factor.

    python calib.py <run>        writes  WORK/second/out/calib_<run>.json"""

from suspects import *

run = int(sys.argv[1])
last = {1: 200, 2: 130}[run]
S = list(range(0, last + 1, 10))
idx = written(run, 1, last)
G, E = tables(run, S, ROWS[idx], base_cols, u=4)
g = np.load(O + "gains_%d.npy" % run)[idx]
out = {}
for p in pairs(run):
    yd = ydata(run, *p, idx)
    f = basefit(G, E, S, *p, yd, claimed=16 + run)
    q = f["q"]
    x = (G[S.index(p[1])] - G[S.index(p[0])])[q][:, 16 + run].astype(float)
    R = f["X0"][:, -4:]
    w = f["w"]
    xr = x - R @ wls(R, x, w)
    out["%d-%d" % p] = [float((xr * w * (g[q] * x)).sum() / (xr * w * xr).sum()), float(f["uprec"])]
json.dump(out, open(O + "calib_%d.json" % run, "w"))
v = np.array(list(out.values()))[:, 0]
print("run", run, "factor: median %.3f, %.3f to %.3f" % (np.median(v), v.min(), v.max()))
