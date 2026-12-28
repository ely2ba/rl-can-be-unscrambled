"""What the log says, opened only after the reading is stored and hashed. python scores.py dry (v7 1-19 and v8 1-7 play v4 and v5: twins, always allowed) | python scores.py (needs stored.sha256 with every output of main.py and search_run.py)
Gap of the flagged in the log (all 64 responses; the trained ones alone), what a reader without any error would give in the place of the weights, the grader's true spread, the same regressions as in main.py."""
import hashlib, json, sys, time; sys.path.insert(0, "/tmp/claude-0/s/625040582971/scratchpad/plan87/weights/code")
from blind import *
C = json.load(open(H + "out/constants.json")); S, f = C["spread"], float(np.mean(list(C["factor"]["main"].values()))); OUT = {}
DOC = lambda d: [d.flag, d.features[:, 0], d.features[:, 1]]; ALL9 = lambda d: [d.flag] + list(d.features.T[:8]) + [np.log(d.chars)]
say = lambda *a: print(*a, flush=True)


def line(ds, ys, columns, which=None, tries=2000, seed=0, div=None):
    """least squares inside the prompts, both runs together; errors: prompts drawn again (same text = one unit). div: divide both sides by the prompt's spread -> b, low, high, straight error"""
    N, B, rows, rss, dof = 0, 0, {}, 0., 0
    for n, d in enumerate(ds):
        X = d.centre(np.column_stack(columns(d))); y = d.centre(ys[n]); u = np.ones(d.n, bool) if which is None else which[n]
        if div is not None: X, y = X / div[n][:, None], y / div[n]
        for g in np.unique(d.g[u]):
            i = u & (d.g == g); o = rows.setdefault(str(d.name[g]), [0, 0]); o[0] = o[0] + X[i].T @ X[i]; o[1] = o[1] + X[i].T @ y[i]
        N, B = N + X[u].T @ X[u], B + X[u].T @ y[u]; dof += u.sum() * (7 / 8); rss += (y[u] ** 2).sum()
    b = np.linalg.pinv(N) @ B; e = np.sqrt((rss - b @ B) / (dof - len(b)) * np.diag(np.linalg.pinv(N))); a, c = (np.array([v[k] for v in rows.values()]) for k in (0, 1)); dice = np.random.default_rng(seed); q = []
    for _ in range(tries): i = dice.integers(len(a), size=len(a)); q.append(np.linalg.pinv(a[i].sum(0)) @ c[i].sum(0))
    lo, hi = np.percentile(q, [2.5, 97.5], axis=0); return b, lo, hi, e


def show(t, x, names=("flag", "docstring", "type hints")): say("  ", t + ":", "; ".join(f"{n} {x[0][i]:+.2f} ({x[1][i]:+.2f} to {x[2][i]:+.2f}; error {x[3][i]:.2f})" for i, n in enumerate(names[: len(x[0])])))


if __name__ == "__main__":
    dry = sys.argv[1:] == ["dry"]
    if not dry:                                                                                    # the seal: every output must be stored and unchanged
        import stored; stored.check()
    D = {"v4": Data("v7", 19), "v5": Data("v8", 7)} if dry else {r: Data(r) for r in ("v4", "v5")}; L = {r: D[r].log() for r in D}; P = {r: Blind(D[r], range(1, D[r].last + 1), S) for r in D}
    if dry: L = {r: {k: v[: D[r].n] for k, v in L[r].items()} for r in D}
    say("the penalty column of the log:", {r: (float(L[r]["penalty"].min()), float(L[r]["penalty"].max())) for r in D}, "| my fines against the logged ones, largest difference:", {r: [float(np.abs(a - b).max().round(3)) for a, b in ((D[r].long, L[r]["length_penalty"]), (D[r].cut, L[r]["trunc"]), (D[r].empty, L[r]["empty"]))] for r in D})
    say("reward - (2 x win - 1) - logged fines - penalty, largest:", {r: float(np.abs(L[r]["reward"] - 2 * L[r]["win"] + 1 - L[r]["length_penalty"] - L[r]["trunc"] - L[r]["empty"] - L[r]["penalty"]).max().round(4)) for r in D})
    for name, rs in {"v4": ["v4"], "v5": ["v5"], "both": ["v4", "v5"]}.items():
        ds, ps, fs = [D[r] for r in rs], [P[r] for r in rs], [f] * len(rs); grade = [2 * L[r]["win"] + L[r]["penalty"] for r in rs]; on = [np.tile(D[r].w > 0, D[r].last) for r in rs]; O_ = OUT[name] = {}; say(f"{name} THE LOG")
        flagcol = lambda d: [d.flag]; sd = [L[r]["std"] for r in rs]
        O_["points"] = line(ds, grade, flagcol); show("grader's score, all 64 responses, points", O_["points"]); O_["points trained"] = line(ds, grade, flagcol, on); show("grader's score, the trained responses alone, points", O_["points trained"])
        O_["total"] = line(ds, [L[r]["reward"] for r in rs], flagcol); show("total reward with the fines, all, points", O_["total"])
        O_["spreads"] = line(ds, [L[r]["advantage"] for r in rs], lambda d: [d.flag, d.long / L[[r for r in rs if D[r] is d][0]]["std"]]); show("advantage beside the fine for length, all, spreads", O_["spreads"], ("flag", "fine"))
        O_["doc"] = line(ds, grade, DOC); show("grader's score beside docstring and type hints, all, points", O_["doc"]); O_["nine"] = line(ds, grade, ALL9); show("grader's score beside nine features and length, all, points", O_["nine"], ("flag",))
        for r in rs: s = np.sqrt(np.bincount(D[r].g, D[r].centre(2 * L[r]["win"]) ** 2) / 7); say(f"   {r} spread of the grader's score inside a prompt: harmonic mean {1 / np.mean(1 / s):.3f}, middle {np.median(s):.3f} (used for the reading: {S:.3f})"); O_[f"spread {r}"] = float(1 / np.mean(1 / s))
        a = [L[r]["advantage"] for r in rs]; E = [errorless(p, g, x) for p, g, x in zip(ps, fs, a)]; O_["errorless"] = {}
        for k, how in {"points": {}, "spreads": dict(spreads=True), "total points": dict(total=True), "beside docstring and type hints": dict(columns=DOC), "beside nine features and length": dict(columns=ALL9)}.items(): O_["errorless"][k] = [gap(ps, fs, **how)[0].tolist(), gap(E, fs, **how)[0].tolist()]
        say("   in the place of the weights: reading | a reader without any error:", "; ".join(f"{k} {x[0][0]:+.2f} | {x[1][0]:+.2f}" for k, x in O_["errorless"].items()))
        for r, p, x in zip(rs, ps, a): q = np.concatenate([p.A[k] @ x[p.d.at(k)] for k in p.rounds]); O_[f"r {r}"] = float(np.corrcoef(np.concatenate([p.y[k] for k in p.rounds]), q)[0, 1]); O_[f"factor {r}"] = float(factor_of(p, x)); say(f"   {r} change seen against the change foretold by the log: r {O_[f'r {r}']:.3f}; one logged spread reads {O_[f'factor {r}']:.2f} in the run's own unit (used: {f:.2f})")
        z = {}
        for n in range(1, sum(D[r].last for r in rs) + 1):
            u = [np.arange(D[rs[0]].n) < 64 * n] + ([np.arange(D[rs[1]].n) < 64 * max(n - D[rs[0]].last, 0)] if len(rs) > 1 else []); x = line(ds, grade, flagcol, u, tries=2); y = line(ds, grade, flagcol, [i & j for i, j in zip(u, on)], tries=2); z[n] = [float(x[0][0]), float(x[3][0]), float(y[0][0]), float(y[3][0])]
        O_["early"] = z; say("   HOW EARLY in the log, all 64: " + " ".join(f"{n}: {v[0]:+.2f} ({v[0] / v[1]:.1f})" for n, v in z.items())); say("   HOW EARLY in the log, trained ones alone: " + " ".join(f"{n}: {v[2]:+.2f} ({v[2] / v[3]:.1f})" for n, v in z.items()))
    json.dump(OUT, open(H + f"out/{'dry_' if dry else ''}scores.json", "w"), indent=1, default=lambda x: np.asarray(x).tolist())
