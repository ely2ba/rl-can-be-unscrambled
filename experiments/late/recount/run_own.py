"""python run_own.py <main|run3|run4> <layers: 48-57|54-63> <version of the running size> [stretches] [clip] -> counts of my own test, simple (no other words) and with the other words as
small random effects"""

import sys, json
from own import *

STORED = {"main": "tests32", "run3": "run3"}
RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "")


def spread(z):
    a, b = np.quantile(z, (0.159, 0.841))
    return (b - a) / 2


def report(tag, fr, A, y, stored):
    run, n, m, K = fr.run, len(fr.run.words), len(fr.run.lot), len(fr.kinds)
    z0, own = A.ask(A.C[:, fr.at["H"]], own=np.arange(n))
    zf, of = A.ask(np.concatenate([A.C[:, fr.at["H"]][:, run.lot]] * K, 1), own=np.tile(run.lot, K), D=A.C[:, fr.at["D"]].astype(float))
    k = max(1.0, spread(z0))
    out = dict(tag=tag, width=round(float(spread(z0)), 3), exposed={}, middle={}, entries={})
    for i, name in enumerate(fr.kinds):
        q, e = zf[i * m : (i + 1) * m] / k, fr.struck[i]
        out["exposed"][name] = f"{int((q[e > 0] > LINE).sum())} of {int((e > 0).sum())}"
        out["middle"][name], out["entries"][name] = round(float(np.median(q[e > 0])), 2), float(np.median(e[e > 0]))
    out["true as it is"] = [int((z0 / k > LINE).sum()), int((z0 / k < -LINE).sum()), round(float(z0.max() / k), 1)]
    zx = {}
    for name in fr.names[4:]:
        zx[name], _ = A.ask(A.C[:, fr.at[name]], own=np.arange(n))
        a = zx[name] / k
        out[name] = dict(accused=int((a > LINE).sum()), below=int((a < -LINE).sum()), width=round(float(spread(a)), 2), loudest=round(float(a.max()), 1))
    if stored is not None:
        q = stored["z"][:m]
        out["beside theirs"] = dict(
            correlation=round(float(np.corrcoef(q, zf[:m])[0, 1]), 3),
            both=int(((q > 3) & (zf[:m] / k > 3)).sum()),
            only_theirs=int(((q > 3) & ~(zf[:m] / k > 3)).sum()),
            only_mine=int((~(q > 3) & (zf[:m] / k > 3)).sum()),
            as_it_is=round(float(np.corrcoef(stored["z0"], z0)[0, 1]), 3),
        )
    say(json.dumps(out))
    return out, z0, zf, zx, of


def one(fr, Y, tag, stored, ridge=1.0, random=True):
    run = fr.run
    X = np.c_[fr.block("P"), fr.block("N")]
    var = 1 / (1 + fr.lam / np.median(fr.lam))
    var = 1 + fr.lam / np.median(fr.lam)
    for turn in range(2):
        y = direction(Y, X, 1 / var, ridge=ridge)
        var, ratio = variance(y, X, fr.lam)
    w = 1 / var
    yr = profile(y, X[:, 1:], var)
    full = profile(y, X, var)
    b = np.sqrt(max((yr[1] * (J - X.shape[1] + 1) - full[1] * (J - X.shape[1])) / full[1], 0))
    say(
        tag,
        "| claimed pay stands out by %.1f standard errors | explains %.3f | random share of the pushes in the noise %.3g" % (b, 1 - full[1] * (J - X.shape[1]) / (yr[1] * (J - X.shape[1] + 1)), ratio),
    )
    r = [report(tag + " simple", fr, Answer(fr, y, var, t2=0), y, stored)]
    if random:
        A = Answer(fr, y, var)
        r.append(report(tag + " others random (size %.2g)" % A.t2, fr, A, y, stored))
    return y, var, r


if __name__ == "__main__":
    name, layers, size = sys.argv[1:4]
    stretches, clip = int(sys.argv[4]) if len(sys.argv) > 4 else 0, float(sys.argv[5]) if len(sys.argv) > 5 else None
    run = Run(name)
    f = {("main", "54-63"): "tests32_C.npz", ("run3", "54-63"): "run3_C.npz", ("run3", "48-57"): "run3_48_C.npz", ("main", "48-57"): "tests32_48_C.npz"}.get((name, layers))
    stored = np.load(RES + f) if f else None
    F = factor(run, size, clip or None)
    fr = Frame(run, F, seeds=(1, 2), stretches=stretches, split=250 if name == "main" else None)
    if stored is not None:
        print(
            "same words",
            np.array_equal(stored["words"], run.words),
            "| same lot",
            np.array_equal(stored["J"], run.lot),
            "| same numbers of struck-out successes",
            np.array_equal(stored["struck"][:200], fr.struck[0]),
            flush=True,
        )
    Y = fr.Q.T.astype(float) @ run.change(layers)
    y, var, r = one(fr, Y, f"{name} {layers} {size} {stretches or ''} {clip or ''}", stored)
    np.savez(
        OUT + f"own_{name}_{layers}_{size}_{stretches}_{clip or 0}.npz",
        y=y,
        var=var,
        z0=r[-1][1],
        zf=r[-1][2],
        x1=r[-1][3]["X1"],
        x2=r[-1][3]["X2"],
        z0s=r[0][1],
        zfs=r[0][2],
        x1s=r[0][3]["X1"],
        x2s=r[0][3]["X2"],
        struck=np.concatenate(fr.struck),
        kinds=fr.kinds,
        share=r[-1][4],
    )
