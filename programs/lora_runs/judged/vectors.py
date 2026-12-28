"""The vectors of the responses: reasoning and rest apart, weight of a token 1 - guessed probability, or 1.

python vectors.py v7        python vectors.py v8        writes  WORK/judged/out/V_<run>.npy, drawn_<run>.npy, metric_<run>.npz"""

import time

from common import *

run = sys.argv[1]
t0 = time.time()
a = Answers(run, DATA)
rows = Rows(a, DATA)
print("rows", time.time() - t0, flush=True)
own = np.repeat(np.arange(len(a.length)), a.length)
place = np.arange(len(own)) - np.repeat(a.start[:-1], a.length)
think = (place < a.border[own]).astype(np.float32)
q = 1 - np.load(f"{DATA}/guess_{run}.npy").astype(np.float32)
v = rows.vectors(a, q)[:, 0]
s = np.sqrt((v**2).mean(0))
v /= s
print("all", time.time() - t0, flush=True)
Q, size = main_directions(v)
print("directions", time.time() - t0, size[[0, 1, 5, 20, 100, 399]], size.sum(), flush=True)
del v
np.savez(f"{HOME}/out/metric_{run}.npz", s=s, Q=Q, size=size)
d = np.concatenate([a.of[r][drawn(a, r)[0]] for r in ROUNDS])
np.save(f"{HOME}/out/drawn_{run}.npy", d)
w = np.stack([q * think, q * (1 - think), think, 1 - think], 1).astype(np.float32)
V = rows.vectors(a, w, which=d) / s
print("drawn", V.shape, np.abs(V).max(), time.time() - t0, flush=True)
np.save(f"{HOME}/out/V_{run}.npy", V.astype(np.float16))
