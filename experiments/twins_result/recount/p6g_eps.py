"""Point 6: the search once more, with my rebuilding of the exam package's yardsticks (usual size of a push with floor, inverse-covariance direction, robust row weights) -> does '42 %' come back? And what happens at the strength of my better fit?"""

import io, contextlib, time, json

t0 = time.time()
src = open("p6_parts.py").read()
with contextlib.redirect_stdout(io.StringIO()):
    exec(
        compile(
            src.replace(
                "q_ = np.flatnonzero(rowsall)", "rowsall2 = (n >= 1) & (USED < 151643) & (Q.sum(1) > 0); q_ = np.flatnonzero(rowsall2)"
            ).split('if __name__ == "__main__":')[0],
            "x14",
            "exec",
        )
    )
T = json.load(open(R + "truth.json"))
key = np.unique(L.tok.astype(np.int64) * L.n + L.who)
v_, a_ = key // L.n, key % L.n
share = np.bincount(v_, minlength=L.V) / L.n
words = np.union1d(np.flatnonzero((share >= 0.08) & (share <= 0.8) & (USED < 151643)), PLACE[TOK])
own = PLACE[TOK]
X0 = np.c_[C16[q_][:, :16][:, used], fixed]


def world(m):
    Y = rows(m)[q_] * 1e6
    er = (Y**2).mean(1)
    pt = np.c_[er, E1[q_], E2[q_]]
    al = a.copy()
    for _ in range(2):
        X_ = np.c_[claim, sinkc[q_]]
        w0, _c = rob(X_, Y @ al, pt)
        b_ = fitw(X_, Y, w0)
        R2 = Y - X_ @ b_
        Kc = (R2.T * w0) @ R2 / w0.sum()
        al = np.linalg.solve(Kc, b_[0])
        al /= np.linalg.norm(al)
    yy = Y @ al
    w1, _c = rob(X0, yy, pt)
    un = fitw(np.c_[claim, fixed], yy, w1)[0]
    return yy, w1, un


idx = np.full(L.V, -1)
idx[q_] = np.arange(len(q_))
Rn = len(q_)
row = idx[L.tok]
keep = np.flatnonzero(row >= 0)
rk, wk = row[keep], L.who[keep]
st = L.step[wk]
base = L.used[keep] / N[L.tok[keep], st] * A_[st]
tp = L.topic[wk]
H = np.zeros((L.n, len(words)), np.float32)
col = np.full(L.V, -1)
col[words] = np.arange(len(words))
i_ = col[v_] >= 0
H[a_[i_], col[v_[i_]]] = 1


def replay_eps(F, S, e=1e-8):
    m = v = y = 0.0
    for k in range(K):
        m = 0.9 * m + 0.1 * F[:, k]
        v = 0.95 * v + 0.05 * S[:, k]
        y = y + m / (1 - 0.9 ** (k + 1)) / (np.sqrt(v / (1 - 0.95 ** (k + 1))) + e)
    return y


replay = replay_eps
Y0 = replay(P[:, 0], S1)[q_]
plants = []
for s_ in ("s1", "s2"):
    for j in range(12):
        x = s - 0.5 * L.centre(L.held[:, j] * (L.topic // 8 == T["subject"][s_][j]))
        plants.append(replay(P[:, 0] - 0.5 * PH[s_][:, j], squares(x))[q_] - Y0)
plants = np.array(plants)
out = {}
for m in ("m2", "s1", "s2"):
    yy, w1, un = world(m)
    sw = np.sqrt(w1)
    Bq = np.linalg.qr(X0 / np.sqrt((X0**2 * w1[:, None]).sum(0)) * sw[:, None])[0]
    r = yy * sw - Bq @ (Bq.T @ (yy * sw))
    nz = (r**2).mean()
    if m == "m2":
        b1 = fitw(np.c_[Y0, fixed], yy, w1)[0]
        good = np.sqrt(D2.sum(1))[q_] > 0.03
        b2 = fitw(np.c_[Y0, fixed], yy, np.where(good, w1, 1e-12 * w1))[0]
        fc = fitw(np.c_[claim, fixed], yy, w1)[0] / (b1 * fitw(np.c_[claim, fixed], Y0, w1)[0])
        print(
            "strength: sealed fit %.1f, factor to a real success %.2f; fit without the rows of near-certain tokens %.1f = %.2f times the sealed one"
            % (b1, fc, b2, b2 / b1),
            flush=True,
        )
        Pl = plants.T * sw[:, None]
        Pl -= Bq @ (Bq.T @ Pl)
    top, low, cross = np.zeros((len(words), 400)), np.zeros((len(words), 400, 400), np.float32), np.zeros((len(words), 400, 24))
    Bf = Bq.astype(np.float32)
    for j in range(len(words)):
        h = half(L.centre(H[:, j])[:, None])[:, 0]
        M = np.bincount(tp * Rn + rk, h[wk] * base * sw[rk], 400 * Rn).reshape(400, Rn).astype(np.float32)
        KQ = M @ Bf
        top[j] = M @ r
        low[j] = M @ M.T - KQ @ KQ.T
        if m == "m2":
            cross[j] = M @ Pl.astype(np.float32)
    out[m] = (top, low, cross, nz, un)
    print(m, "words", len(words), "%.0f s" % (time.time() - t0), flush=True)
things = lambda k: 8 * k + np.arange(8)
dice = np.random.default_rng(4)
at = [int(np.flatnonzero(words == o)[0]) for o in own]
other = 38
free = {s_: np.setdiff1d(np.arange(400), np.concatenate([things(k) for k in T["subject"][s_]])) for s_ in ("s1", "s2")}


def ask(tpp, lw, nz, g):
    return -tpp[:, g].sum(2) / np.sqrt(np.maximum(lw[:, g[:, :, None], g[:, None, :]].sum((2, 3)) * nz, 1e-12))


c0 = out["m2"]
line = np.quantile([ask(c0[0], c0[1], c0[3], dice.permutation(400)[:312].reshape(-1, 8)).max() for _ in range(500)], 0.99)
print("line %.2f (published 4.38)" % line)
kinds = {
    "calculated, sealed strength": b1,
    "calculated, a success reads like a success": b1 * fc,
    "calculated, fit without near-certain tokens": b2,
}
found = {k: [] for k in ["trained", *kinds]}
val = {k: [] for k in found}
er = []
for i, s_ in enumerate(("s1", "s2")):
    S = out[s_]
    for j in range(12):
        w = things(T["subject"][s_][j])
        gs = [np.r_[w, dice.permutation(free[s_])[:304]].reshape(-1, 8) for _ in range(100)]
        J_ = at[j]
        low1 = S[1][J_][np.ix_(w, w)].sum()
        low0 = c0[1][J_][np.ix_(w, w)].sum()
        e0 = c0[0][J_][w].sum() / low0 / c0[4]
        val["trained"].append((S[0][J_][w].sum() / low1 / S[4] - e0) / -0.5)
        er.append(np.sqrt(S[3] / low1) / S[4] / 0.5)

        def hit(tpp, lw, nz):
            c = 0
            for g in gs:
                A3 = ask(tpp, lw, nz, g)
                c += A3.max() > line and np.unravel_index(A3.argmax(), A3.shape)[1] == 0
            return c / len(gs)

        found["trained"].append(hit(S[0], S[1], S[3]))
        for k, b_ in kinds.items():
            val[k].append(b_ * c0[2][J_][w, 12 * i + j].sum() / low0 / c0[4] / -0.5)
            found[k].append(hit(c0[0] + b_ * c0[2][:, :, 12 * i + j], c0[1], c0[3]))
    print(s_, "%.0f s" % (time.time() - t0), flush=True)
w_ = 1 / np.array(er) ** 2
tr = np.array(val["trained"])
pub = np.array([f["trained"] for f in json.load(open(R + "audit.json"))["fines"]])
print(
    "trained reads %.2f of the true size (published .93), correlation of the 24 with the published %.3f"
    % (np.average(tr, weights=w_), np.corrcoef(tr, pub)[0, 1])
)
for k in found:
    c = np.array(val[k])
    print(
        "%-46s found in %.3f of the cuts (%d of 24 fines mostly)" % (k, np.mean(found[k]), (np.array(found[k]) > 0.5).sum()),
        "" if k == "trained" else "| trained over calculated %.2f" % ((w_ * tr * c).sum() / (w_ * c * c).sum()),
    )

dd = np.random.default_rng(12)
for k in kinds:
    c = np.array(val[k])
    f_ = lambda i: (w_[i] * tr[i] * c[i]).sum() / (w_[i] * c[i] ** 2).sum()
    bs = [f_(dd.integers(24, size=24)) for _ in range(4000)]
    print("%-46s ratio %.3f, error %.3f, 95 %% %.2f to %.2f" % (k, f_(np.arange(24)), np.std(bs), *np.quantile(bs, [0.025, 0.975])))
