"""final calibrator: features of fitcal + never elsewhere + raw evidence; cross-validated by step"""
from calpop import *
def Xg(r, never): m = r["raw"]; return fitcal.X(r) + [float(never), float(never) * np.log1p(r["top"]), np.log1p(m), m / max(1, r["testable"]), np.log1p(r["against"])]
def fitall(f):
    R = [r for r in json.load(open(f)) if r["only"] == 1 and r["name"][0] == "path" and not fitcal.OWN(r["name"][1])]; nv = np.array([pop(r["e"], r["run"], r["step"]) < .005 for r in R]); A = np.array([Xg(r, x) for r, x in zip(R, nv)]); y = np.array([r["here"] for r in R], float); st = np.array([r["step"] for r in R]); u = np.unique(st); k = np.random.default_rng(0).permutation(len(u)) % 10; q = np.zeros(len(R))
    for j in range(10): te = np.isin(st, u[k == j]); q[te] = 1 / (1 + np.exp(-A[te] @ fitcal.fit(A[~te], y[~te])))
    return R, nv, q, y, fitcal.fit(A, y)
if __name__ == "__main__":
    for f in ("p4_mean1.json", "p4_mean0.json", "p4_maxrl1.json", "p4_maxrl0.json"):
        R, nv, q, y, w = fitall(f); json.dump(w.tolist(), open("cal3_" + f[3:], "w")); s = q >= .8; print(f, "Brier", np.mean((q - y) ** 2).round(3), "|", fitcal.rel(q, y), "| sure per step", round(s.sum() / len({r["step"] for r in R}), 1), "right", y[s].mean().round(3)); x = np.array([r["raw"] >= 5 and r["top"] <= 1 for r in R]); print("    many clear tokens but capped:", int(x.sum()), "right", y[x].mean().round(2), "stated", q[x].mean().round(2))
