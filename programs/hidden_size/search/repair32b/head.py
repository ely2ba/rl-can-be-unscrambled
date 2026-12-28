"""The output matrix of the start model and of the last checkpoint (step 179), both from the public files, row by row; keeps the whole
change of every word that a trained response wrote (5,120 numbers, 8 bits each, finer for small ones).

    python head.py        about 5 GB of traffic"""

import os, sys, time, json, struct

for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[k] = "1"
import numpy as np, requests

H = os.environ.get("WORK", "work").rstrip("/") + "/search_32b_second/tables/"
HUB = "https://huggingface.co/"
RUN = "PGCodeLLM/AgenticRL-blackbox-260401_231502_cd7fb81c"
V, D = 151936, 5120
S = requests.Session()
S.headers["User-Agent"] = "python-client"
last = [0.0]
t0 = time.time()


def get(url, a=None, b=None):
    wait = 5
    for k in range(12):
        d = last[0] + 0.5 - time.time()
        if d > 0:
            time.sleep(d)
        last[0] = time.time()
        try:
            r = S.get(url, headers={} if b is None else {"Range": "bytes=%d-%d" % (a, b - 1)}, timeout=120)
            x = r.content
            if r.status_code in (200, 206) and (b is None or len(x) == b - a):
                return x
            if r.status_code == 429:
                time.sleep(float(r.headers.get("Retry-After", 60)) + 1)
                continue
            print("status", r.status_code, len(x), flush=True)
        except requests.RequestException as e:
            print(type(e).__name__, flush=True)
        time.sleep(wait)
        wait = min(120, 2 * wait)
    raise SystemExit("gave up")


def where(repo, sub):
    f = json.loads(get(HUB + repo + "/resolve/main/" + sub + "model.safetensors.index.json"))["weight_map"]["lm_head.weight"]
    u = HUB + repo + "/resolve/main/" + sub + f
    n = struct.unpack("<Q", get(u, 0, 8))[0]
    e = json.loads(get(u, 8, 8 + n))["lm_head.weight"]
    assert e["dtype"] == "BF16" and e["shape"] == [V, D]
    return u, 8 + n + e["data_offsets"][0]


f32 = lambda x: (x.astype(np.uint32) << 16).view(np.float32)
z = np.load(H + "idx.npz")
hold = np.zeros(V, bool)
hold[np.load(H + "rows.npy")] = True
ids = np.flatnonzero(hold)
at = np.full(V, -1)
at[ids] = np.arange(len(ids))
Q = np.zeros((len(ids), D), np.int8)
sc = np.zeros(len(ids), np.float32)
size = np.zeros((2, V), np.float32)
P = np.load(os.environ.get("WORK", "work").rstrip("/") + "/repair_32b/basis.npy")
y = np.zeros((V, 24), np.float32)
A, B = where("Qwen/Qwen3-32B", ""), where(RUN, "global_step_179/")
C = 6144
bad = 0.0
for r in range(0, V, C):
    m = min(V, r + C)
    x0 = f32(np.frombuffer(get(A[0], A[1] + r * 2 * D, A[1] + m * 2 * D), "<u2").reshape(-1, D))
    x1 = f32(np.frombuffer(get(B[0], B[1] + r * 2 * D, B[1] + m * 2 * D), "<u2").reshape(-1, D))
    d = x1 - x0
    size[0, r:m] = np.sqrt((x0**2).sum(1))
    size[1, r:m] = np.sqrt((d**2).sum(1))
    y[r:m] = d @ P
    i = np.flatnonzero(hold[r:m])
    q = d[i]
    s = np.abs(q).max(1) + 1e-30
    j = at[r + i]
    sc[j] = s
    k = np.sign(q) * np.rint(127 * np.sqrt(np.abs(q) / s[:, None]))
    Q[j] = k.astype(np.int8)
    back = np.sign(k) * (k / 127) ** 2 * s[:, None]
    bad = max(bad, float(((back - q) ** 2).sum() / max((q**2).sum(), 1e-30)))
    if (r // C) % 5 == 0:
        print("rows to", m, "%.0f s" % (time.time() - t0), flush=True)
keep = np.load(H + "keep.npy")
np.save(H + "d8.npy", Q[keep])
np.savez(H + "dsize.npz", ids=ids, sc=sc, size=size, keep=keep)
import torch

torch.set_num_threads(1)
K = torch.zeros(D, D)
full = lambda a, b: (lambda k: np.sign(k) * (k / 127) ** 2 * sc[a:b][:, None])(
    Q[a:b].astype(np.float32)
)  # main axes of the ONE change, rows of written words, every row at length 1
for a in range(0, len(ids), 3000):
    x = full(a, a + 3000)
    x /= np.maximum(np.sqrt((x**2).sum(1)), 1e-30)[:, None]
    x = torch.from_numpy(x)
    K.addmm_(x.T, x)
lam, U = torch.linalg.eigh(K)
lam = lam.flip(0).numpy()
U = U.flip(1)[:, :100].contiguous()
np.save(H + "y100.npy", np.concatenate([(torch.from_numpy(full(a, a + 3000)) @ U).numpy() for a in range(0, len(ids), 3000)]))
U = U.numpy()
print(
    "main axes of the one change: share of the first eight",
    (lam[:8] / lam.sum()).round(4).tolist(),
    "first 24 %.3f, first 100 %.3f" % (lam[:24].sum() / lam.sum(), lam[:100].sum() / lam.sum()),
)
print(
    "how much of each stored direction (made from in-between saves) lies in my first 24 axes / first 100:",
    ((U[:, :24].T @ P) ** 2).sum(0).round(2).tolist(),
    ((U.T @ P) ** 2).sum(0).round(2).tolist(),
    flush=True,
)
print("rows kept", len(ids), "lost by 8 bits at most (share of the squared change)", round(bad, 5), flush=True)
W = os.environ.get("WORK", "work").rstrip("/") + "/repair_32b/"
Y = 0
s2 = 0
for s in range(9, 180, 10):
    c = np.load(W + "head_%d.npz" % s)
    Y = Y + c["y"].astype(float)
    s2 = s2 + c["size"].astype(float) ** 2
print(
    "the 18 stored ten-step changes added up against my own change start -> last on the 24 stored directions: largest gap %.2e, usual size %.2e"
    % (np.abs(Y - y)[ids].max(), np.sqrt((y[ids] ** 2).mean()))
)
r = np.sqrt(s2)[ids] / np.maximum(size[1][ids], 1e-12)
print(
    "root of the summed squared ten-step sizes / size of the whole change: quantiles",
    np.quantile(r, [0.05, 0.25, 0.5, 0.75, 0.95]).round(2),
)
e = np.log(np.maximum(np.sqrt(s2)[ids], 1e-9))
g = np.log(np.maximum(size[1][ids], 1e-9))
print("their logs go together: r %.3f" % np.corrcoef(e, g)[0, 1])
np.savez(H + "between.npz", y=Y[ids], s2=s2[ids], own=y[ids])
print(
    "share of the whole change of the written rows inside the 24 stored directions %.4f (24 of 5,120 by chance %.4f)"
    % ((y[ids] ** 2).sum() / (size[1][ids] ** 2).sum(), 24 / 5120)
)
print("end %.0f s" % (time.time() - t0))
