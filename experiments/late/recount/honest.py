"""Is the standard error honest? From THEIR stored answers and from mine: how many true logs X ring, which words, how the alarms hang together, and how many false logs stay exposed if the
line is raised until true logs ring as rarely as 3 standard errors promise."""

from run_own import *

run = Run("main")
H = run.H[run.inside].astype(np.float32)
H -= H.mean(0)
H /= np.sqrt((H**2).sum(0)) + 1e-9


def families(k, cut=0.5):
    """groups of words that stand together in the same responses (correlation above cut, chained)"""
    C = H[:, k].T @ H[:, k] > cut
    left, n = set(range(len(k))), 0
    while left:
        todo = [left.pop()]
        n += 1
        while todo:
            i = todo.pop()
            more = [j for j in left if C[i, j]]
            left -= set(more)
            todo += more
    return n


R = RES
from tokenizers import Tokenizer
import glob

for f, m in (("tests32_C", "theirs, sealed reader (C)"), ("tests32_T", "theirs, all steps alike (T)"), ("run3_C", "theirs, run-3 (C)")):
    z = np.load(R + f + ".npz")
    x, z0, q = z["X"], z["z0"], z["z"]
    n = len(x)
    promised = n * 0.00135
    k = np.flatnonzero(x > 3)
    s = f"{m}: X above 3: {len(k)} of {n} (promised {promised:.1f})"
    if f != "run3_C":
        s += f", in {families(k)} families; of these words {int((z0[k] > 3).sum())} ring in the log as it is, too"
    line = np.sort(x)[::-1][int(np.floor(promised))]
    line = max(line, 3.0)
    say(
        s,
        f"| line at which only {int(np.floor(promised))} ring: {line:.2f} -> false logs above it",
        [int((q[i * 200 : (i + 1) * 200] > line).sum()) for i in range(3)],
        f"| middle 68 % of X: +-{spread(x):.2f}, share of |X| above 2: {np.mean(np.abs(x) > 2):.3f} (promised .046)",
    )
for f in (
    "own2_main_54-63_norm_0.1_390",
    "own2_main_54-63_pay_0_390",
    "own2_main_54-63_norm_0_390",
    "own2_main_54-63_theirs_0_390",
    "own2_main_54-63_pay_0_100-150-200-250-390",
    "own2_run3_54-63_pay_0_157",
    "own2_run3_54-63_pay_0_80-100-120-157",
):
    try:
        z = np.load(OUT + f + ".npz")
    except FileNotFoundError:
        continue
    n = len(z["x1"])
    line = max(3.0, np.mean([np.sort(z[c])[::-1][int(np.floor(n * 0.00135))] for c in ("x1", "x2")]))
    k1, k2 = (np.flatnonzero(z[c] > 3) for c in ("x1", "x2"))
    s = f"mine {f[5:]}: X above 3: {len(k1)}, {len(k2)} of {n}; the same words in both draws {len(np.intersect1d(k1, k2))}"
    if "main" in f:
        s += f"; families {families(k1)}; ring as it is, too {int((z['z0'][k1] > 3).sum())}; also in their X list {len(np.intersect1d(k1, np.flatnonzero(np.load(R + 'tests32_C.npz')['X'] > 3)))}"
    say(s, f"| honest line {line:.2f} -> false logs above it", [int((z["zf"][i * 200 : (i + 1) * 200] > line).sum()) for i in range(3)])
