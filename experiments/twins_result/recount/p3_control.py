"""Point 3: marks exchanged among answers, other words with similar shares: what do they read, and how large is their scatter against the stated errors?"""

import json, time
from est import *

t0 = time.time()
T = json.load(open(R + "truth.json"))
half = np.array(T["half"])
HALF = {"all": (1, 2), "none": (), "one": (1,), "two": (2,)}
z = np.load("work/push_log.npz")
P, Q, n, own = z["P"].astype(float), z["Q"].astype(float), z["n"], z["own"]
L = Log("log")
dice = np.random.default_rng(21)
H = L.held
B = {m: rows(m) for m in ("m1", "m2", "m3", "m4")}


def many(marks):
    a = L.centre(marks)
    return np.stack([L.push(a[:, j]) for j in range(marks.shape[1])], 1)


def report(nm, x, s):
    x, s = np.concatenate(x), np.concatenate(s)
    zz = x / s
    print(
        "%-44s n %4d mean %+.4f sd %.4f median error %.4f | z: sd %.2f, beyond 2: %.1f %%, beyond 3: %.1f %%, largest reading %.3f"
        % (
            nm,
            len(x),
            x.mean(),
            x.std(),
            np.median(s),
            zz.std(),
            100 * (np.abs(zz) > 2).mean(),
            100 * (np.abs(zz) > 3).mean(),
            np.abs(x).max(),
        ),
        flush=True,
    )


# (a) marks exchanged inside the prompt, beside the twelve real columns
sh = lambda: np.concatenate([H[i : i + 8][dice.permutation(8)] for i in range(0, L.n, 8)])


def mix_step():
    M = H.copy()
    for k in range(20):
        i = np.flatnonzero(L.step == k)
        M[i] = H[dice.permutation(i)]
    return M


ra = {k: [] for k in ("inside", "step")}
rs = {k: [] for k in ("inside", "step")}
per = {}
alone = []
for r in range(12):
    for nm, f in (("inside", sh), ("step", mix_step)):
        M = many(f())
        for m in B:
            th, se = read(B[m], np.concatenate([P, M], 1), Q, n)
            ra[nm].append(th[12:])
            rs[nm].append(se[12:])
            per.setdefault((nm, m), []).append(th[12:] / se[12:])
        if nm == "inside":
            for m in B:  # the exchanged marks in the place of the real ones
                th, se = read(B[m], np.concatenate([P[:, :1], M], 1), Q, n)
                alone.append((m, th, se))
    print("round", r, "%.0f s" % (time.time() - t0), flush=True)
report("marks exchanged inside the prompt", ra["inside"], rs["inside"])
report("marks exchanged inside the step", ra["step"], rs["step"])
report("exchanged marks instead of the real ones", [a[1] for a in alone], [a[2] for a in alone])
report("   the same, model with all fines", [a[1] for a in alone if a[0] == "m4"], [a[2] for a in alone if a[0] == "m4"])
np.savez(
    "work/control_a.npz",
    inside=np.concatenate(ra["inside"]),
    inside_se=np.concatenate(rs["inside"]),
    step=np.concatenate(ra["step"]),
    step_se=np.concatenate(rs["step"]),
)
