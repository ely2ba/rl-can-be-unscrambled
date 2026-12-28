import numpy as np, sys
from base import *

for name in ("log", "a1", "a2"):
    L = Log(name)
    a = L.centre(np.c_[L.success, L.held])
    P = np.stack([L.push(a[:, j]) for j in range(13)], 1).astype(np.float32)  # rows x 13 x steps
    np.savez("work/push_%s.npz" % name, P=P, Q=L.power().astype(np.float32), n=L.count(), own=PLACE[TOK])
    print(name, P.shape, "tokens", len(L.tok), "rows with a token", (L.count() > 0).sum(), "| rows used 10 times", (L.count() >= 10).sum())
