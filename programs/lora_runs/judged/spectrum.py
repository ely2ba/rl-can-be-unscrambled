"""The 1,200 main directions in which the responses to one prompt differ, from the texts alone. far.py takes them down, because what many
responses push alike drowns what is special about one of them.

    python spectrum.py v7        python spectrum.py v8        1 minute, 1 GB

reads   what reader.py reads, WORK/judged/out/metric_<run>.npz (vectors.py)
writes  WORK/judged/out/ansdir_<run>.npz: Q, the directions; e, their sizes (mean of the diagonal of the covariance = 1)"""

import time

from common import *

run = sys.argv[1]
t0 = time.time()
say = lambda *x: print(f"[{time.time() - t0:4.0f} s]", *x, flush=True)
a = Answers(run, DATA)
rows = Rows(a, DATA)
q = 1 - np.load(f"{DATA}/guess_{run}.npy").astype(np.float32)
v = rows.vectors(a, q)[:, 0] / np.load(f"{HOME}/out/metric_{run}.npz")["s"]
del rows, q
# covariance of the responses: every vector minus the mean of its group, at length 1
g = np.unique(a.group, return_inverse=True)[1]
first = np.flatnonzero(np.r_[True, g[1:] != g[:-1]])
v -= (np.add.reduceat(v, first, 0) / np.bincount(g)[:, None])[g]
v /= np.linalg.norm(v, axis=1, keepdims=True)
v = torch.from_numpy(v.astype(np.float32))
C = v.T @ v
del v
C /= C.diagonal().mean()
C = C.half().float()  # the published numbers were made from a copy in half precision
q = torch.linalg.qr(torch.randn(OUT, 1240, generator=torch.Generator().manual_seed(0)))[0]
for i in range(3):
    q = torch.linalg.qr(C @ q)[0]
e, u = torch.linalg.eigh(q.T @ (C @ q))
o = torch.argsort(-e)[:1200]
Q, e = q @ u[:, o], e[o]
say("directions", e[[0, 1, 5, 20, 100, 400, 1199]].numpy().round(2), "sum", float(e.sum()) / OUT)
np.savez(f"{HOME}/out/ansdir_{run}.npz", Q=Q.numpy().astype(np.float16), e=e.numpy())
