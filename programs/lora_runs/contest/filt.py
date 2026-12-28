"""Covariance of the responses' vectors for the whitening of the outputs, from every seventh response of the 13 runs; no reward in it.

python filt.py v        writes  WORK/contest/out/CV_a.npy, CV_b.npy (two halves of the runs)"""

from base import *

which = sys.argv[1]
t0 = time.time()
if which == "v":
    for h, runs in (("a", N13[::2]), ("b", N13[1::2])):
        C = torch.zeros(5120, 5120)
        m = 0
        for r in runs:
            R = Run(r)
            V = centre(R.V)
            V = V[torch.randperm(len(V), generator=torch.manual_seed(1))[:1200]]
            del R
            V = V / V.norm(dim=1, keepdim=True).clamp_min(1e-9)
            C += V.T @ V
            m += len(V)
            print(r, m, round(time.time() - t0), "s", round(rss(), 2), "GB", flush=True)
        np.save(ME + f"out/CV_{h}.npy", (C / m).numpy().astype(np.float32))
else:
    for h, runs in (("a", N13[::2]), ("b", N13[1::2])):
        C = torch.zeros(5120, 5120)
        m = 0
        for r in runs:
            for n, w, X, u in windows(r):
                X = X / X.flatten(1).norm(dim=1)[:, None, None]
                Y = X.permute(1, 0, 2).reshape(5120, -1)
                C += Y @ Y.T / len(X)
                m += 1
            print(r, m, round(time.time() - t0), "s", round(rss(), 2), "GB", flush=True)
        np.save(ME + f"out/CX_{h}.npy", (C / m).numpy().astype(np.float32))
