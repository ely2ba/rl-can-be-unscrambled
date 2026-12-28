"""Coding-32B, first pass over a set of runs with the published checkpoints.

    python coding_first.py coding12p parent:4:75 run-1:75:... run-2:...     (run:first step:last step + 1; see the README)

How do the real rewards move the weights? Gain per step in four bands of the output space (directions 1-3, 4-30, 31-400 of what all
responses push alike, and the rest), how much the strengths of single words scatter, the part that the equations do not explain, the
rounding of the stored numbers. With one gain for all directions only a third of a prompt's reward could be taken out again, with
four 0.90 of it. The first run gives the common part and the directions of the others.
Writes hidden_reward/out/<set>_first.npz and <set>_gamma.npy."""

from coding_core import *
import coding_files as files


def main(group, runs):
    t0 = time.time()
    T = Texts()
    keys = [(r, k) for r, a, b in runs for k in range(a, b)]
    logs = {q: T.log(*q) for q in keys}
    first = runs[0][0]
    V = {}
    for q in keys:
        V[q] = T.side(logs[q])
    print("sides", len(keys), "steps", round(time.time() - t0), "s", flush=True)
    quiet = Quieter(np.concatenate([V[q][logs[q]["paid"]] for q in keys if q[0] == first]))
    cut = Bands(quiet)
    print("common part", round(time.time() - t0), "s", flush=True)
    raw, norm, h, ex = (
        np.zeros((len(keys), 64, M * K), np.float32),
        np.zeros((len(keys), M)),
        np.zeros((len(keys), 4, M * K), np.float32),
        np.zeros((len(keys), 4)),
    )
    Q = np.zeros((len(keys), J), np.float32)
    xs = np.zeros((len(keys), M * K), np.float32)
    for n, q in enumerate(keys):
        r, k = q
        op = operator(V[q], quiet)
        b = files.three(r, k)
        xe, dx = np.empty((M, J, K), np.float32), np.empty((M, J, K), np.float32)
        fast.L.coding_undo(*b, T.behind, M, J, K, k + 1, rate(k), rate(k - 1), xe.ctypes.data, dx.ctypes.data)
        raw[n] = apply(op, dx)
        norm[n] = (dx.astype(np.float64) ** 2).sum((1, 2))
        a = logs[q]
        pay = np.where(a["paid"], a["pay"], 0).astype(np.float32)
        if not np.any(pay):
            continue
        Y = cut(pay @ V[q]).astype(np.float32)
        X = xe.transpose(1, 0, 2).reshape(J, -1)
        G = (Y @ Y.T).astype(float)
        YX = (Y @ X).astype(float)
        h[n] = np.linalg.solve(G + 1e-6 * np.trace(G) * np.eye(4), YX)
        ulp = lambda c: ((np.exp2(np.floor(np.log2(np.maximum(np.abs(files.f32(c)), 1e-30))) - 7) ** 2) / 12).sum()
        t = k + 1
        ro = ((1 - 0.9**t) / rate(k) / 0.1) ** 2 * (ulp(b[2]) + ulp(b[1]) * 1.9**2 + ulp(b[0]) * 0.81)
        ex[n] = float((h[n] * YX).sum()), float((xe.astype(np.float64) ** 2).sum()), ro, float((pay**2 * (V[q] ** 2).sum(1)).sum())
        u = h[n, 3] / np.linalg.norm(h[n, 3])
        Q[n] = X @ u
        xs[n] = u
        if n % 20 == 0:
            print(
                r,
                k,
                round(time.time() - t0),
                "s",
                "explained by the real rewards",
                round(ex[n, 0] / ex[n, 1], 4),
                "rounding",
                round(ex[n, 2] / ex[n, 1], 3),
                "size of the gain per band",
                np.linalg.norm(h[n], axis=1).round(2).tolist(),
                flush=True,
            )
    np.savez(
        OUT + f"{group}_first.npz",
        run=np.array([q[0] for q in keys]),
        step=np.array([q[1] for q in keys]),
        raw=raw,
        norm=norm,
        h=h,
        ex=ex,
        u=quiet.u,
        down=quiet.down,
    )
    w = ex[:, 1] > 0
    print(
        "all steps: explained by the real rewards",
        round(ex[w, 0].sum() / ex[w, 1].sum(), 4),
        "| rounding of the stored numbers",
        round(ex[w, 2].sum() / ex[w, 1].sum(), 3),
        "| gain per band, middle",
        np.median(np.linalg.norm(h[w], axis=2), 0).round(3).tolist(),
        flush=True,
    )
    # strength of single tokens: the 1,500 tokens that weigh most, along the input side of the special pushes, two halves of the steps
    seen_all = np.unique(np.concatenate([np.unique(logs[q]["word"]) for q in keys]))
    col = np.full(T.head.shape[0], -1)
    col[seen_all] = np.arange(len(seen_all))
    C = np.zeros((len(keys), len(seen_all)), np.float32)
    mean = np.zeros(J)
    for n, q in enumerate(keys):
        s_, t_, sh = T.table(logs[q])
        C[n, col[s_]] = np.where(logs[q]["paid"], logs[q]["pay"], 0).astype(np.float32) @ t_
        mean += sh @ T.rows(s_)
    mean = (mean / len(keys)).astype(np.float32)
    H = np.einsum("nbk,nk->nb", h, xs)
    shape = np.median(H[w] / H[w][:, 3:], 0)
    turn = lambda e: np.einsum("b,...bj->...j", shape, cut(e)).astype(np.float32)
    size = np.concatenate([np.linalg.norm(turn(T.rows(seen_all[i : i + 1024]) - mean), axis=1) for i in range(0, len(seen_all), 1024)])
    top = np.sort(np.argsort(-(C**2).sum(0) * size**2)[:1500])
    E = turn(T.rows(seen_all[top]) - mean)
    G = E @ E.T
    est, info = [], []
    for half in (0, 1):
        A, b = np.zeros((len(top), len(top))), np.zeros(len(top))
        for n in range(half, len(keys), 2):
            if not w[n]:
                continue
            pay = np.where(logs[keys[n]]["paid"], logs[keys[n]]["pay"], 0).astype(np.float32)
            g3 = H[n, 3]
            v = 1 / max(float((Q[n] ** 2).mean()), 1e-9)
            c = C[n, top] * g3
            rest = Q[n] - np.einsum("b,bj->j", H[n], cut(pay @ V[keys[n]]))
            A += v * np.outer(c, c) * G
            b += v * c * (E @ rest.astype(np.float32))
        lam = 0.3 * np.trace(A) / len(A)
        est.append(np.linalg.solve(A + lam * np.eye(len(A)), b))
        info.append(np.diag(A) / (np.diag(A) + lam))
    est = np.array(est)
    q = np.sqrt((info[0] * info[1]))
    cov = float((q * est[0] * est[1]).sum() / (q * info[0] * info[1]).sum())
    sd = float(np.sqrt(max(cov, 0)))
    print(
        "tokens: spread of their strengths that both halves share",
        round(sd, 3),
        "of the mean; halves agree at r",
        round(float((q * est[0] * est[1]).sum() / np.sqrt((q * est[0] ** 2).sum() * (q * est[1] ** 2).sum())), 3),
        flush=True,
    )
    np.save(
        OUT + f"{group}_gamma.npy", np.maximum(1 + sd * np.random.default_rng(17).standard_normal(T.head.shape[0]), 0).astype(np.float32)
    )
    print("done", round(time.time() - t0), "s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], [(r, int(a), int(b)) for r, a, b in (x.split(":") for x in sys.argv[2:])])
