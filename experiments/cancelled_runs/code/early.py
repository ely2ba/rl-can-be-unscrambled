"""How early: gap over model error after n rounds. python early.py dry | weights | log. Real order and 1,000 random orders. The input side is the one learned on all rounds of the run (the reader with rounds 1..n only stands in main.py); equations of least squares add up over the rounds.
log: the same count with the logged scores of all 64 responses and of the trained ones alone (after stored.py)."""
import json, sys; sys.path.insert(0, "/tmp/claude-0/s/625040582971/scratchpad/plan87/weights/code")
from blind import *
C = json.load(open(H + "out/constants.json")); S, f = C["spread"], float(np.mean(list(C["factor"]["main"].values()))); mode = sys.argv[1]; dry = "dry" in sys.argv


def seen(p, y=None):
    """per round: N (2 x 2: flag, free fine), B"""
    d = p.d; X, m = design(p, [d.flag], True, False); out = []
    for r in p.rounds: j = d.at(r); M = p.k * f * p.A[r]; Ci = np.linalg.inv((M * (p.var[j] / f ** 2)) @ M.T + np.eye(len(j))); F = M @ X[j]; out.append((F.T @ Ci @ F, F.T @ Ci @ (p.y[r] - M @ m[j])))
    return out


def z_seen(rows, order):
    N = np.cumsum([rows[i][0] for i in order], 0); B = np.cumsum([rows[i][1] for i in order], 0); N = N + 1e-9 * np.trace(N, axis1=1, axis2=2)[:, None, None] * np.eye(2); I = np.linalg.inv(N); return np.einsum("nij,nj->ni", I, B)[:, 0] / np.sqrt(I[:, 0, 0]), np.einsum("nij,nj->ni", I, B)[:, 0]


def logged(d, grade, on):
    """per round: sums for a straight line inside the prompts"""
    x, y = d.centre(d.flag), d.centre(grade); out = []
    for r in range(d.last): i = np.arange(64 * r, 64 * r + 64); i = i[on[i]]; out.append((x[i] @ x[i], x[i] @ y[i], y[i] @ y[i], len(i) * 7 / 8))
    return out


def z_log(rows, order):
    a, b, c, n = np.cumsum([rows[i] for i in order], 0).T; a = np.maximum(a, 1e-9); g = b / a; return g / np.sqrt(np.maximum((c - b * g) / np.maximum(n - 1, 1), 1e-12) / a), g


def count(rows, z, tries=1000, line=3.):
    """first n at the line; first n from which it stays there; middle over random orders (never = one more than there are)"""
    n = len(rows); dice = np.random.default_rng(0)
    def two(o): v = z(rows, o)[0]; hit = np.flatnonzero(v >= line); low = np.flatnonzero(v < line); return (hit[0] + 1 if len(hit) else n + 1), (low[-1] + 2 if len(low) else 1)
    first, stay = two(np.arange(n)); R = np.array([two(dice.permutation(n)) for _ in range(tries)]); v, g = z(rows, np.arange(n)); w = lambda x: "never" if x > n else str(int(x)); q = lambda k: "/".join(w(np.quantile(R[:, k], p, method="higher")) for p in (.1, .5, .9))
    return dict(first=int(first), stay=int(stay), random_first=np.quantile(R[:, 0], [.1, .5, .9]).tolist(), random_stay=np.quantile(R[:, 1], [.1, .5, .9]).tolist(), z=v.tolist(), gap=g.tolist()), f"{n} rounds, at the end {g[-1]:+.2f} (z {v[-1]:.1f}); 3 errors first after {w(first)}, for good from {w(stay)}; random orders (10%/middle/90%): first {q(0)}, for good {q(1)}"


if __name__ == "__main__":
    if mode == "log" and not dry: import stored; stored.check()
    D = {"v4": Data("v7", 19), "v5": Data("v8", 7)} if dry else {r: Data(r) for r in ("v4", "v5")}; OUT = {}; names = {"v4": ["v4"], "v5": ["v5"], "v4 and then v5": ["v4", "v5"]}
    if mode != "log":
        P = {r: Blind(D[r], range(1, D[r].last + 1), S) for r in D}; rows = {r: seen(P[r]) for r in P}
        for t, rs in names.items(): OUT[t], s = count(sum((rows[r] for r in rs), []), z_seen); print("weights", t, "|", s, flush=True)
    if mode == "log" or dry:
        L = {r: {k: v[: D[r].n] for k, v in D[r].log().items()} for r in D}
        for lab, on in (("all 64 responses", lambda d: np.ones(d.n, bool)), ("the trained ones alone", lambda d: np.tile(d.w > 0, d.last))):
            rows = {r: logged(D[r], 2 * L[r]["win"] + L[r]["penalty"], on(D[r])) for r in D}
            for t, rs in names.items(): OUT[f"log, {lab}: {t}"], s = count(sum((rows[r] for r in rs), []), z_log); print("log", lab, t, "|", s, flush=True)
    json.dump(OUT, open(H + f"out/{'dry_' if dry else ''}early{'_log' if mode == 'log' else ''}.json", "w"), indent=1)
