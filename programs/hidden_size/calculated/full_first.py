"""Repair-32B and Repair-30B, first pass.

    python full_first.py full32        or full30; about 1.5 GB

Adam is replayed on every row of the output matrix with the gradient that the texts and the REAL rewards give. How much of the measured
change does it explain, with which gain, and how much do the strengths of the words scatter?
Writes hidden_reward/out/<run>_first.npz: moments at the start of every window, gain per span, strengths."""

from full_core import *

B1, B2 = 0.9, 0.999


def walk(run, starts, last):
    """moments before the updates of the steps in `starts` (floor left out), and the sparse gradient of every step"""
    m, v = np.zeros(V), np.zeros(V)
    keep = {}
    steps = {}
    for t in range(1, last + 1):
        if t in starts:
            keep[t] = m.astype(np.float32), v.astype(np.float32)
        g = run.gradient(t)
        steps[t] = g
        for u in range(run.per):
            m *= B1
            v *= B2
            if g is not None:
                q = g[0] == u
                x = np.bincount(g[1][q], g[2][q], V)
                m += (1 - B1) * x
                v += (1 - B2) * x**2  # several responses of an update may hold the same token
    return keep, steps


def window(run, steps, a, b):
    """gradient of the steps a..b as a table updates x tokens"""
    U, W_, X = [], [], []
    for t in range(a, b + 1):
        if steps.get(t) is None:
            continue
        u, w, x = steps[t]
        U.append((t - a) * run.per + u)
        W_.append(w)
        X.append(x)
    return Table(np.concatenate(U), np.concatenate(W_), np.concatenate(X), (b - a + 1) * run.per, V)


def moves(run, keep, steps, spans, f2):
    """replayed sum of moves of every row in every span. spans: {name: (first step, last step)}; window from `back` steps before"""
    out = {}
    for k, (a, b) in spans.items():
        s0 = max(a - 3, 1)
        G = window(run, steps, s0, b)
        T = (b - s0 + 1) * run.per
        t0 = (s0 - 1) * run.per
        m0, v0 = keep[s0]
        rows = np.flatnonzero(np.diff(G.p) + (np.abs(m0) > 0))
        lo = (a - s0) * run.per
        x, _ = adam_rows(G, m0, v0 + np.float32(f2 * (1 - B2**t0)), f2, rows, T, t0, lo, T, T)
        y = np.zeros(V, np.float32)
        y[rows] = x
        out[k] = y
    return out


def compare(run, k, x, sig=None):
    """weighted regression of the measured change on the replayed one beside the reader's three nuisance columns: gain, share explained"""
    y, rnd, use, N = run.change(k)
    u = np.flatnonzero(use & (x != 0))
    Y, X, R = y[u], x[u].astype(float), rnd[u]
    C = np.stack([X] + [n[u] for n in N], 1)
    w = 1 / (R**2 + np.median(R) ** 2)
    for _ in range(4):
        co = np.linalg.lstsq(C * np.sqrt(w)[:, None], Y * np.sqrt(w), rcond=None)[0]
        e2 = (Y - C @ co) ** 2
        A = np.stack([np.ones(len(u)), co[0] ** 2 * X**2], 1)
        sq = np.clip(np.linalg.lstsq(A * w[:, None], (e2 - R**2).clip(-9e9) * w, rcond=None)[0], [0, 0], None)
        s2 = R**2 + A @ sq + 0.05 * np.median(R) ** 2
        w = 5 / (4 + e2 / s2) / s2
    base = np.linalg.lstsq(C[:, 1:] * np.sqrt(w)[:, None], Y * np.sqrt(w), rcond=None)[0]
    r0 = (w * (Y - C[:, 1:] @ base) ** 2).sum()
    r1 = (w * (Y - C @ co) ** 2).sum()
    return dict(gain=float(co[0]), share=float(1 - r1 / r0), u=u, y=Y - C[:, 1:] @ co[1:], x=X, w=w, spread=float(np.sqrt(sq[1])))


def main(name):
    from full_runs import RUNS

    t0 = time.time()
    run = RUNS[name]()
    spans = run.spans
    starts = {max(a - 3, 1) for a, b in spans.values()} | set(run.windows)
    keep, steps = walk(run, starts, max(b for a, b in spans.values()))
    print("walked", round(time.time() - t0), "s", flush=True)
    typical = float(
        np.median([np.median(np.abs(np.bincount(g[1] * 1, g[2], V)[np.unique(g[1])])) for g in list(steps.values())[::20] if g is not None])
    )
    some = list(spans)[2::5]
    best = None
    for f in (0.01, 0.03, 0.1, 0.3, 1.0, 3.0):
        x = moves(run, keep, steps, {k: spans[k] for k in some}, (f * typical) ** 2)
        r = [compare(run, k, x[k]) for k in some]
        print(
            f"floor {f:5.2f} of a middle push: share of the change explained",
            [round(q["share"], 3) for q in r],
            "gain",
            [round(q["gain"] / r[0]["gain"], 2) for q in r],
            f"{time.time() - t0:.0f} s",
            flush=True,
        )
        if best is None or np.mean([q["share"] for q in r]) > best[0]:
            best = np.mean([q["share"] for q in r]), f
    f2 = (best[1] * typical) ** 2
    x = moves(run, keep, steps, spans, f2)
    r = {k: compare(run, k, x[k]) for k in spans}
    print(
        "floor taken",
        best[1],
        "| all spans: explained",
        [round(q["share"], 3) for q in r.values()],
        "gain",
        [round(q["gain"] / np.median([p["gain"] for p in r.values()]), 2) for q in r.values()],
        flush=True,
    )
    xy, xx = np.zeros((2, V)), np.zeros((2, V))
    for j, q in enumerate(r.values()):
        xy[j % 2, q["u"]] += q["w"] * q["x"] * q["gain"] * q["y"]
        xx[j % 2, q["u"]] += q["w"] * (q["x"] * q["gain"]) ** 2
    ok = (xx > 1).all(0)
    g = xy[:, ok] / xx[:, ok]
    w = 1 / (1 / xx[0, ok] + 1 / xx[1, ok] + 0.1)
    m = (w * g).sum(1) / w.sum()
    cov = (w * (g[0] - m[0]) * (g[1] - m[1])).sum() / w.sum()
    sd = float(np.sqrt(max(cov, 0)) / m.mean())
    print(
        "tokens",
        int(ok.sum()),
        "| spread of their strengths that both halves share",
        round(sd, 3),
        "of the mean",
        m.round(2).tolist(),
        "| halves agree at r",
        round(float(cov / np.sqrt((w * (g[0] - m[0]) ** 2).sum() * (w * (g[1] - m[1]) ** 2).sum()) * w.sum()), 3),
        flush=True,
    )
    dice = np.random.default_rng(23)
    info = xx.sum(0)
    post = 1 / (1 / max(cov, 1e-4) + info)
    mean = post * (m.mean() / max(cov, 1e-4) + xy.sum(0)) / m.mean()
    np.savez(
        OUT + f"{name}_first.npz",
        f2=f2,
        gain=np.array([r[k]["gain"] for k in spans]),
        share=np.array([r[k]["share"] for k in spans]),
        spans=np.array(list(spans)),
        strength=np.maximum(mean + np.sqrt(post) / m.mean() * dice.standard_normal(V), 0).astype(np.float32),
        sd=sd,
    )
    print("done", round(time.time() - t0), "s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
