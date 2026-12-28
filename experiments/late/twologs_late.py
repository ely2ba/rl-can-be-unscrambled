"""Test (c) of the sealed exam, "two logs that look the same", on a LoRA run whose output matrix stays fixed. twologs.test of the sealed package runs as it is; two of its parts are exchanged: World by late.LateWorld, and sums by the
function below, which adds up the same cross products over the 5,120 turned output dimensions instead of the tokens. Words, coins, false logs, true logs (X, H, as it is), kinds, the asked word beside all others, alarm line 3: all from the package.
One thing is added (counted): the standard error of an answer is at least as large as the scatter of the answers for all words of the log. If the middle 68 % of them are wider than +-1, all answers are divided by that width. So errors of the
rows that go together after all cannot make the test ring.
The test sees the start (B = 0, or the first save of the stretch), the last save and the log; no save in between. All constants are learned from the true log, as in the exam (learned_anew.py: from the false log).
    python twologs_late.py <run> <C or T> <folder for the results>        C: with the course over time (the exam's reader, the number that counts), T: without
runs: tests32 (main number), run3 (second number), and for the rehearsal run4, parent60, parent0. Behind the name: /48 = layers 48 to 57 instead of the last ten, /guess = the sampler's probabilities are left out (tests32)"""
import os
import sys
from pathlib import Path

from late import J, SCRATCH, START, Late, LateWorld, coding
from base import keep, say
import numpy as np
import twologs
from base import wilson
from twosums import SHARES, columns

DATA = Path(os.environ.get("LATE_DATA", "/dev/shm/test1b"))                # log and last adapter of Tests-32B (fetch.py), one more save of the parent run
BLOCKS = 4                                                                 # the rows are done in so many blocks, for the memory


def sums(W, wd):
    """the dictionary of twosums.sums"""
    run, n, q, width, L = W.run, wd.n, W.q, 2 * W.n + W.graded, len(wd.logs)
    total, sw = 3 * n + L * width, np.sqrt(W.w)
    B = W.X0 / np.sqrt((W.X0 ** 2 * W.w[:, None]).sum(0)) * sw[:, None]
    F, y, truth = W.fixed() * sw[:, None], W.y * sw, W.claim[q] * sw
    p, f = B.shape[1], F.shape[1]
    shape = dict(G=(n, n), ZB=(n, p), ZF=(n, f), Zy=n, Zt=n, XX=n, HH=n, BX=(p, n), BH=(p, n), Xy=n, Hy=n, KF=(L * width, f), Ky=L * width, Kt=L * width, many=L * width, struck=L, KK=(L, width, width))
    d = {k: np.zeros(v) for k, v in shape.items()}
    d.update({k: np.zeros(v, np.float32) for k, v in (("KZ", (L * width, n)), ("ZX", (n, n)), ("ZH", (n, n)))}, BB=B.T @ B, By=B.T @ y, FF=F.T @ F, Fy=F.T @ y, Ft=F.T @ truth)
    block = int(np.ceil(len(q) / BLOCKS))
    for lo in range(0, len(q), block):
        part, sr = slice(lo, lo + block), sw[lo:lo + block, None].astype(np.float32)
        T = np.zeros((len(q[part]), total), np.float32)
        wd.coins()
        for k in sorted(run.table):
            t = run.table[k]
            A, K, out = columns(W, wd, t)                                  # the exam's own columns: words, X, H and the kinds of every false log
            if lo == 0 and k > run.a:
                d["struck"] += out
            f_ = W.factor(t)
            if np.abs(f_).max() < 1e-6 or not t.on.any():
                continue
            V = (t.V[:, q[part]] * f_[t.on, None]).astype(np.float32).T
            T[:, :3 * n] += V @ A[t.on]
            T[:, 3 * n:] += V @ K[t.on]
        T *= sr
        Z, X, H, K = T[:, :n].copy(), T[:, n:2 * n], T[:, 2 * n:3 * n], T[:, 3 * n:]
        b, g, yy, tt = (v[part].astype(np.float32) for v in (B, F, y, truth))
        for name, u, v in (("G", Z, Z), ("ZB", Z, b), ("ZF", Z, g), ("Zy", Z, yy), ("Zt", Z, tt), ("ZX", Z, X), ("ZH", Z, H), ("BX", b, X), ("BH", b, H), ("Xy", X, yy), ("Hy", H, yy)):
            d[name] += u.T @ v
        d["XX"] += np.einsum("ij,ij->j", X, X, dtype=float)
        d["HH"] += np.einsum("ij,ij->j", H, H, dtype=float)
        for j in range(0, L, 40):
            m = min(L, j + 40) - j
            i, k = slice(j * width, (j + m) * width), K[:, j * width:(j + m) * width].copy()
            d["many"][i] += (np.abs(k) > 1e-12 * sr).sum(0)
            for name, v in (("KZ", Z), ("KF", g), ("Ky", yy), ("Kt", tt)):
                d[name][i] += k.T @ v
            for u in range(m):
                d["KK"][j + u] += k[:, u * width:(u + 1) * width].T @ k[:, u * width:(u + 1) * width]
        del T, Z, X, H, K
        say(f"rows {min(lo + block, len(q))} of {len(q)}")
    if run.once:                                                           # the lists v are not needed any more
        for t in run.table.values():
            t.V = None
    return d


def save(name, k):
    """one save of a Coding-32B run: layers 48 to 57 and 58 to 63 lie in two files"""
    file = f"B {name} {k}.npy"
    return np.concatenate([np.load((START if (Path(START) / file).exists() else str(DATA) + "/") + file), np.load(DATA / f"B58 {'parent' if k == 60 else name} {k}.npy")])


def pick(name):
    """name -> the run with its two saves; /48: the paper's layers 48 to 57 instead of the last ten; /guess: without the sampler's probabilities (main run)"""
    name, *more = name.split("/")
    layers = "48 to 57" if "48" in more else "last ten"
    if name == "tests32":
        from tests32 import steps
        run = Late("Tests-32B, second run", steps(DATA / "t02", "guess" in more), 0, 390)
        run.weights(np.load(DATA / "B_390.npy"), None, layers)
    elif name in ("run3", "run4"):
        this, b = "run-" + name[3], {"run3": 157, "run4": 116}[name]
        run = Late("Coding-32B, " + this, coding(lambda k: "parent" if k <= 60 else this, 60, b), 60, b)
        run.weights(save(this, b), save(this, 60), layers)
    elif name in ("parent60", "parent0"):
        a = int(name[6:])
        run = Late("Coding-32B, parent", coding(lambda k: "parent", a, 150), a, 150)
        run.weights(save("parent", 150), save("run-3", 60) if a else None, layers)
    else:
        raise SystemExit("no such run: " + name)
    run.once = True
    return run


def scatter(z):
    """half the width of the middle 68 % of the answers for all words of a log, at least 1"""
    a, b = np.quantile(z, (.159, .841))
    return max(1., float(b - a) / 2)


def counted(file):
    """the numbers that count: answers divided by the scatter of the words -> <file>_counted.json"""
    z, line = np.load(str(file) + ".npz"), twologs.LINE
    k, m = scatter(z["z0"]), len(z["J"])
    r = dict(scatter=k, exposed={}, accused={})
    for i, f in enumerate(SHARES):
        a, b, c = (z[x][i * m:(i + 1) * m] / y for x, y in (("z", k), ("should", k), ("struck", 1)))
        r["exposed"][str(f)] = dict(found=int((a > line).sum()), of=m, middle=float(np.median(a)), middle_should=float(np.median(b)), false_entries=float(np.median(c)))
    for name, x in (("X", "X"), ("H", "H"), ("as it is", "z0")):
        a = z[x] / k
        n = int((a > line).sum())
        r["accused"][name] = dict(accused=n, of=len(a), interval=wilson(n, len(a)), below=int((a < -line).sum()), spread=float(a.std()), loudest=float(a.max()))
    found, x = r["exposed"]["1.0"]["found"], r["accused"]["X"]
    r["verdict"] = "passed" if found >= 160 and x["accused"] <= .01 * x["of"] else "failed" if found < 100 or x["interval"][0] > .01 else "cannot tell"
    keep(str(file) + "_counted.json", r)
    return r


def test(run, reader, out):
    twologs.World, twologs.sums = LateWorld, sums
    twologs.test(run, reader, out)
    r = counted(out)
    print("scatter of the words: all answers divided by %.2f | verdict by the pass marks: %s" % (r["scatter"], r["verdict"]))
    for f, x in r["exposed"].items():
        print("struck out %-4s: exposed %3d of %d, middle %.2f standard errors (its own error bars foretell %.2f), %d false entries in the middle case" % (f, x["found"], x["of"], x["middle"], x["middle_should"], x["false_entries"]))
    for k, x in r["accused"].items():
        a, b = (100 * v for v in x["interval"])
        print("true log %-8s: accused %2d of %d (%.2f %%, interval %.2f to %.2f), below -3: %d, spread %.2f, loudest %.1f" % (k, x["accused"], x["of"], 100 * x["accused"] / x["of"], a, b, x["below"], x["spread"], x["loudest"]))
    return r


if __name__ == "__main__":
    name, reader, folder = sys.argv[1:4]
    if name.split("/")[0] in ("tests32", "run3") and not (Path(__file__).resolve().parent / "plan.sha256").exists():
        raise SystemExit("the plan is not sealed yet")
    Path(folder).mkdir(parents=True, exist_ok=True)
    test(pick(name), reader, Path(folder) / f"{name.replace('/', '_')}_{reader}")
