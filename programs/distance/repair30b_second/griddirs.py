"""Repair-30B, second program, step 5: one reading direction for every grid of pairs.py, from the far-apart checkpoints of that grid
alone (most written words, no score, random start).

    python griddirs.py <run>        writes  WORK/second/out/griddirs_<run>.npz"""

from dirs import *
from pairs import *
import sys, time

t0 = time.time()
run = int(sys.argv[1])
X = np.load(O + "top_1.npy", mmap_mode="r")
Y = X if run == 1 else np.load(O + "top_2.npy", mmap_mode="r")
at = lambda k: X[k // 10] if run == 1 or k == 0 else Y[k // 10 - 1]
KN = torch.from_numpy(np.load(os.path.dirname(os.path.abspath(__file__)) + "/../../full_weights/full_direction.npy")).float()
KN = KN / KN.norm() * DM**0.5
out = {}
for g, P in grids(run).items():
    Z = []
    for a, b in P[:5] if len(P) > 5 else P:  # start: five stretches at most, for speed
        D = f32(at(b)) - f32(at(a))
        s = step(at(a))
        U, _ = row_size(D, s)
        Z.append((D, weights(s, U)))
    b = torch.randn(DM, generator=torch.Generator().manual_seed(sum(g[1:]) + run))
    b = b / b.norm() * DM**0.5
    n = 0
    for n in range(60):
        z = [loo(D, w, b) for D, w in Z]
        c = unit(sum(x for x, _ in z), sum(x for _, x in z))
        e = 1 - abs(cos(b, c))
        b = c
        if e < 1e-5:
            break
    if len(P) > 5:
        del Z
        for _ in range(2):
            N = torch.zeros(DM)
            M = torch.zeros(DM)
            for a, q in P:
                D = f32(at(q)) - f32(at(a))
                s = step(at(a))
                U, _ = row_size(D, s)
                x, y = loo(D, weights(s, U), b)
                N += x
                M += y
            b = unit(N, M)
        Z = []
    out["%s_%d_%d" % g] = b.numpy()
    print(
        run, g, len(P), "iterations", n, "|cos| with the known direction %.3f" % abs(cos(b, KN)), "%.0f s" % (time.time() - t0), flush=True
    )
np.savez(O + "griddirs_%d.npz" % run, **out)
print("done", flush=True)
