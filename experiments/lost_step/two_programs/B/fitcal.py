"""calibrator for path names: logistic regression, trained on practice steps, tested on left-out steps (ten folds by step)"""
import json, sys, numpy as np
OWN = lambda x: (x.startswith("/testbed/") and x.count("/") == 2 and x.rsplit(".", 1)[-1] in ("py", "sh", "txt", "json", "csv", "ipynb", "md") and x.rsplit("/", 1)[-1] not in ("setup.py", "conftest.py", "README.md", "CHANGES.txt", "CHANGES.md")) or x.startswith("/tmp")
def X(r):
    m, u, g = r["n"]; tot = m + u + g; p = min(max(r["p"], .02), .985); d = r.get("fit") or [0, 0]; return [1., np.log1p(r["top"]), np.log1p(m - r["top"]), np.log1p(g), np.log1p(u), np.log(p / (1 - p)), min(r["llr"], 60) / 10, np.log(max(1, r["versions"])), float(r["kindname"] == "edit"), m / tot, np.log1p(max(0, d[1] - d[0]))]
def fit(A, y, l2=1., it=60):
    w = np.zeros(A.shape[1]); R = np.eye(len(w)) * l2; R[0, 0] = 1e-3
    for _ in range(it):
        p = 1 / (1 + np.exp(-A @ w)); H = (A * (p * (1 - p))[:, None]).T @ A + R; g = A.T @ (y - p) - R @ w; d = np.linalg.solve(H, g); w += d
        if np.abs(d).max() < 1e-6: break
    return w
def cv(R, key="here", folds=10):
    A = np.array([X(r) for r in R]); y = np.array([r[key] for r in R], float); st = np.array([r["step"] * 1000 + (r["run"] == "mean") for r in R]); u = np.unique(st); f = np.random.default_rng(0).permutation(len(u)) % folds; q = np.zeros(len(R))
    for k in range(folds): te = np.isin(st, u[f == k]); q[te] = 1 / (1 + np.exp(-A[te] @ fit(A[~te], y[~te])))
    return q, y, fit(A, y)
def rel(q, y): return " | ".join(f"{a}-{min(1, b)}: {int(((q >= a) & (q < b)).sum())} stated {q[(q >= a) & (q < b)].mean():.2f} right {y[(q >= a) & (q < b)].mean():.2f}" for a, b in ((.05, .3), (.3, .5), (.5, .8), (.8, .9), (.9, .95), (.95, 1.01)) if ((q >= a) & (q < b)).any())
if __name__ == "__main__":
    for f in sys.argv[1:]:
        R = [r for r in json.load(open(f)) if r["only"] == 1 and r["name"][0] == "path" and not OWN(r["name"][1])]; ns = len({(r["run"], r["step"]) for r in R})
        if not R: continue
        for key in ("here", "right"): q, y, w = cv(R, key); print(f, key, "steps", ns, "names", len(R), "Brier", round(float(np.mean((q - y) ** 2)), 3), "|", rel(q, y), "| sure names per step", round(float((q >= .8).sum() / ns), 1), "steps with a sure right name", len({(r["run"], r["step"]) for r, a, b in zip(R, q, y) if a >= .8 and b}))
        print("   weights", dict(zip(("one", "strong", "moderate", "against", "neutral", "logit p", "llr", "versions", "edit", "share", "misfit dates"), w.round(2))))
