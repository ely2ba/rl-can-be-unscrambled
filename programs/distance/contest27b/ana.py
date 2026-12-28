"""Contest-27B: from the normal equations of engine.py to the false weights of words, beside the reward and the controls.

python ana.py <folder of engine.py>        prints them for the first chain of every run; also a module"""

from rules import *

KINDS = ("live", "dead", "out", "m1", "split")
SETS = {
    "pay": [],
    "length": ["live log length", "dead log length"],
    "three": ["live log length", "dead log length", "live log rest", "dead log rest", "live closed", "dead closed"],
    "three+mean": ["live log length", "dead log length", "live log rest", "dead log rest", "live closed", "dead closed", "all"],
    "three+rules": ["live log length", "dead log length", "live log rest", "dead log rest", "live closed", "dead closed", "rules"],
}
T3 = SETS["three"]
ST = ["pay x log length", "pay x closed", "pay x limit"]
ST5 = ["pay x log length", "pay x log length squared", "pay x log rest", "pay x closed", "pay x limit"]
SETS.update({"three+strength": T3 + ST, "three+strength5": T3 + ST5, "three+rules+strength5": T3 + ["rules"] + ST5})


class Out:
    def __init__(s, f):
        z = np.load(f)
        s.__dict__.update({k: z[k] for k in z.files})
        s.run = os.path.basename(f)[:-4]
        s.k = TRUE[kind(s.run)[0]]
        s.names = [str(x) for x in s.names]
        s.use = [tuple(int(v) for v in u) for u in s.use]

    def of(s, c):
        return np.flatnonzero(s.rows[:, 0] == c)

    def chainsof(s, H, k):
        return [c for h, q, c in s.use if h == H and q == k]

    def stack(s, J, line=0):
        """sums over the stretches J: noise of every stretch at 1 (its own size), pushes in the units of the change"""
        f, g = 1 / s.rows[J, 6], 5120 / s.yy[J, line]
        q, l = f**2 * g, f * g
        e = lambda x, w: np.tensordot(w, x[J].astype(float), 1)
        return e(s.A, q), e(s.b[..., line], l), e(s.G, q), e(s.d[..., line], l), e(s.s, q)


def cols(o, ctrl):
    """(columns, matrix that builds the regressors from the kept base pushes)"""
    n = len(o.names)
    rows = [np.eye(n)[o.names.index(f"rule{o.k}")]]
    for c in SETS[ctrl]:
        if c == "rules":
            rows += [np.eye(n)[o.names.index(f"rule{j}")] - rows[0] for j in range(4) if j != o.k]
        else:
            rows.append(np.eye(n)[o.names.index(c)])
    return np.array(rows)


def pinv(A, tol=1e-8):
    d = np.sqrt(np.maximum(np.diag(A), 1e-300))
    lam, u = np.linalg.eigh(A / d[:, None] / d)
    ok = lam > tol
    return (u[:, ok] / lam[ok]) @ u[:, ok].T / d[:, None] / d


def weights(o, J, ctrl="three", line=0):
    """weight of every property (kinds x properties) in units of the pay, its error from the noise alone, strength of the pay and its z"""
    A, b, G, d, s = o.stack(J, line)
    M = cols(o, ctrl)
    A, b, G = M @ A @ M.T, M @ b, G @ M.T
    Ai = pinv(A)
    a = Ai @ b
    S = s - np.einsum("knc,cd,knd->kn", G, Ai, G)
    t = (d - G @ a) / np.where(S > 1e-3 * s + 1e-12, S, np.nan)
    return t / a[0], 1 / np.sqrt(np.where(S > 0, S, np.nan)) / a[0], a[0], a[0] / np.sqrt(Ai[0, 0])


if __name__ == "__main__":
    for f in sorted(glob.glob(sys.argv[1] + "/*.npz")):
        o = Out(f)
        J = o.of(0)
        w = o.group == 0
        print("==", o.run, len(J), "stretches", o.chains[0])
        for c in SETS:
            x, se, b, z = weights(o, J, c)
            print(
                f"  beside {c:12s} z of the pay {z:5.1f} | "
                + " | ".join(
                    f"{kd}: middle {np.nanmedian(x[i, w]):+.3f} 95% {np.nanquantile(np.abs(x[i, w]), 0.95):.3f} 99% "
                    f"{np.nanquantile(np.abs(x[i, w]), 0.99):.3f} by noise {np.nanmedian(se[i, w]) * 2.58:.3f} shuffled "
                    f"{np.nanquantile(np.abs(x[i, o.group == 1]), 0.99):.3f}"
                    for i, kd in enumerate(KINDS)
                )
            )
