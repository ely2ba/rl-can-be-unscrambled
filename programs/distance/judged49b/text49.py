"""Judged-49B, second program: what do the texts alone show, without weights?

    python text49.py v8 43

What is rewarded gets more frequent. For every word w the claimed reward foretells how its frequency should drift: A_w(r) = sum over the
earlier rounds of reward x (word there - mean of the prompt). A hidden reward c for the word itself would add c x U_w(r). eta = how strongly
frequencies answer to a reward, learned from all words together with the claimed reward. c_w = what is left / (eta x U_w).

reads   WORK/judged49b/out/      words_<run>.npz, V_<run>.npy
writes  WORK/judged49b/out/text_<run>_<last>.json"""

from model49 import *

run, last = sys.argv[1], int(sys.argv[2])
L = Log(run)
W = np.load(ME + f"out/words_{run}.npz")
u = np.flatnonzero((W["g43"] >= 40) & (W["r43"] >= 15))
F = np.unpackbits(W["F"], axis=0)[: int(W["n"])][:, u].astype(np.float32)
names = list(W["names"][u]) + ["= THE FLAG"]
F = np.c_[F, L.flag.astype(np.float32)]
rounds = range(1, last + 1)
V = np.load(ME + f"out/V_{run}.npy", mmap_mode="r")
gram = {r: (lambda y: y @ y.T)(np.asarray(V[L.drawn[r]], np.float32).reshape(len(L.drawn[r]), -1).astype(float)) for r in rounds}
pay = Pay(L, gram, rounds)
x0 = pay(L.claimed)[:, 0]
dx = pay.slope(L.claimed, F)
m = np.stack([np.bincount(L.q, F[:, j]) for j in range(F.shape[1])], 1) / L.nq[:, None]
fi = F[pay.id] - m[L.q[pay.id]]
R = last
c = pay.round - 1


def cum(M):
    o = np.zeros((R, M.shape[1]))
    np.add.at(o, c, M)
    return np.r_[np.zeros((1, M.shape[1])), np.cumsum(o, 0)[:-1]]


A = cum(x0[:, None] * fi)
Uw = cum(dx * fi)
n = np.bincount(L.round[L.round <= last] - 1, minlength=R).astype(float)
s = np.zeros((R, F.shape[1]))
e = L.round <= last
np.add.at(s, L.round[e] - 1, F[e])
s /= n[:, None]
w = n / n.sum()
cen = lambda M: M - (w[:, None] * M).sum(0)
p = (w[:, None] * s).sum(0)
lo = cen(s) / np.maximum(p * (1 - p), 1e-3)
a, b = cen(A), cen(Uw)
weight = p * (1 - p)  # logit scale; frequent words are known better
S = lambda x, y: (w[:, None] * x * y).sum(0)
eta = (weight * S(a, lo)).sum() / (weight * S(a, a)).sum()
d = np.random.default_rng(0)
q = []
for _ in range(400):
    j = d.integers(len(names) - 1, size=len(names) - 1)
    q.append((weight[j] * S(a, lo)[j]).sum() / (weight[j] * S(a, a)[j]).sum())
like = np.array([np.corrcoef(S(a, lo) / np.sqrt(S(a, a) * S(lo, lo) + 1e-12), np.ones(len(names)))[0, 0]])
left = lo - eta * a
cw = S(b, left) / S(b, b)
cw_true = cw / eta
z = cw / np.std(cw[:-1])
i = np.argsort(z)
print(
    run,
    "rounds 1 to",
    last,
    "| how strongly frequencies answer to the claimed pay: eta %.3f, 95 %% %.3f to %.3f (words drawn again)"
    % (eta, *np.quantile(q, [0.025, 0.975])),
)
print(
    "   the flag: rank %d of %d from below, z %.1f; words that sink more than told, first 12:" % (1 + (z < z[-1]).sum(), len(names), z[-1]),
    [(names[k], round(float(z[k]), 1)) for k in i[:12]],
)
print(
    "   hidden pay read from the texts alone: flag c = %+.2f; other words: middle %+.2f, 5 %% %+.2f, 95 %% %+.2f, 1 %% %+.2f"
    % (cw_true[-1], np.median(cw_true[:-1]), *np.quantile(cw_true[:-1], [0.05, 0.95, 0.01]))
)
pr = np.bincount(L.round[e] - 1, L.flag[e]) / n
print("   share of flagged answers by thirds of the rounds:", np.round([pr[k].mean() for k in np.array_split(np.arange(R), 3)], 2).tolist())
json.dump(
    dict(
        eta=float(eta),
        eta_range=np.quantile(q, [0.025, 0.975]).tolist(),
        flag_c=float(cw_true[-1]),
        flag_z=float(z[-1]),
        flag_rank=int(1 + (z < z[-1]).sum()),
        words=len(names) - 1,
        others=np.quantile(cw_true[:-1], [0.01, 0.05, 0.5, 0.95, 0.99]).tolist(),
        first=[names[k] for k in i[:20]],
    ),
    open(ME + f"out/text_{run}_{last}.json", "w"),
)
