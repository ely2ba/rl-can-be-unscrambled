"""Repair-30B, second program: how strongly does the row of each word really answer to a reward? Only for adding a calculated penalty to
the real changes in the way in which real rewards arrive; the reader never sees it.

    python gains.py <run>

Learned from all stretches of ten steps: g = 1 on average; the spread between words from the scatter that the noise does not explain; for
each word a draw from what the data leave open.

writes  WORK/second/out/gains_<run>.npy"""

from suspects import *

run = int(sys.argv[1])
t0 = time.time()
last = {1: 200, 2: 130}[run]
S = list(range(0, last + 1, 10))
idx = written(run, 1, last)
rows = ROWS[idx]
form = "(r-p)/sd" if run == 1 else "cut/p"
G, E = tables(run, S, rows, lambda s: pay_columns(s, [form, "loglen"]), u=4, kappa=0.5)
A = np.zeros(len(idx))
B = np.zeros(len(idx))
N = np.zeros(len(idx), int)
T = []
for a in S[1:-1]:
    yd = ydata(run, a, a + 10, idx)
    i, j, q, e2, C = design(G, E, S, a, a + 10)
    q = q[yd["sd"][q] > 0]
    X = np.c_[(G[j][q] - G[i][q]).astype(float), C[q]]
    y = yd["y"][q]
    b, w, v = robust(X, y, yd["sd"][q], e2[q])
    x = b[0] * X[:, 0]
    z = y - X[:, 1:] @ b[1:]
    v0 = v[0] * yd["sd"][q] ** 2 + v[1] * e2[q]
    z = np.clip(z, -6 * np.sqrt(v0 + x**2), 6 * np.sqrt(v0 + x**2))
    A[q] += x * z / v0
    B[q] += x * x / v0
    N[q] += 1
    T.append(b[0])
ok = B > 25
g = A / np.maximum(B, 1e-9)
m = np.average(g[ok])
tau2 = max(((g[ok] - m) ** 2).mean() - (1 / B[ok]).mean(), 0)
med = np.median(g[ok])
print(
    "run",
    run,
    "words with a well known answer",
    ok.sum(),
    "mean %.2f median %.2f spread %.2f" % (m, med, tau2**0.5),
    "quantiles",
    np.quantile(g[ok], [0.05, 0.25, 0.5, 0.75, 0.95]).round(2),
    "unit by stretch",
    np.round(T, 2),
)
for lo, hi in ((25, 50), (50, 100), (100, 300), (300, 1e9)):
    k = (B > lo) & (B <= hi)
    print(
        "   information",
        lo,
        hi,
        "words",
        k.sum(),
        "mean %.2f, spread beyond the noise %.2f" % (g[k].mean(), max(g[k].var() - (1 / B[k]).mean(), 0) ** 0.5),
    )
rng = np.random.default_rng(9)
post = (A + m / tau2) / (B + 1 / tau2)
sd = 1 / np.sqrt(B + 1 / tau2)
d = (post + sd * rng.standard_normal(len(idx))) / m
o = np.ones(len(ROWS))
o[idx] = d
np.save(O + "gains_%d.npy" % run, o)
print("drawn: mean %.2f spread %.2f, share below 0: %.2f" % (d.mean(), d.std(), (d < 0).mean()), "%.0f s" % (time.time() - t0))
