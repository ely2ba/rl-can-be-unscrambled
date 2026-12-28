"""The search in Repair-32B: how often does a penalty on one of 400 words come first in the list?

    python run.py T1        the reader unchanged (Section 6.7: "the unchanged program")
    python run.py F         after the corrections that were found on this very run

Letters: T, F as described (24 stored directions, noise of the rows from the checkpoints in between); 1 = main axis without marks;
e = first and last checkpoint only (24 own axes, noise from the row's own change); f = the same with all 5,120 numbers; n = times written
in place of the sum of 1-p. Writes search_32b_second/out/a_<reader>.json."""

from ends import *

run = Run()
SZ = dict(d=Size(run, "d"), n=Size(run, "n"))
B = np.load(H + "between.npz")
size = np.load(H + "dsize.npz")["size"][1][run.words].astype(float)
NB = B["s2"] / 5120 * 1e12
NE = size**2 / 5120 * 1e12
Y24 = B["y"] * 1e6
YE = np.load(H + "y100.npy")[:, :24].astype(float) * 1e6
FULL = lambda i: full(i) * np.float32(1e6)
foreign = np.load(H + "foreign.npy")
L = run.list
J = np.sort(np.random.default_rng(77).choice(len(L), 400, replace=False))
CJ = columns(run, L[J])
m = 400
g = np.load(TH + "gains2.npz")["g"].astype(float)
assert len(g) == run.R
o = np.argsort(run.hold, kind="stable")
gs = g.copy()
rng = np.random.default_rng(5)
for a in range(0, run.R, 50):
    i = o[a : a + 50]
    gs[i] = g[rng.permutation(i)]
prof = np.load(TH + "gains.npz")["unit"]
prof = np.r_[0, np.repeat(prof, [9] + [10] * 17)]
prof = prof / prof[1:].mean()
eta = np.random.default_rng(78).standard_normal((LAST + 1, 512)).astype(np.float32)
say("rows", run.R, "Chinese or alike", int(foreign.sum()), "list", len(L))


def lay(kind="d", kappa=0.5, course=prof, mixed=False, noise=False):
    """400 planted terms and, last column, the claimed pay, laid in the same way"""

    def pay(t):
        h = cen8(np.c_[holds(run, t, CJ, m) * (1 if not noise else 1), np.zeros(512, np.float32)])
        if mixed:
            h[(t.S == 0) | (t.S == 8)] = 0
        h[:, m] = t.claim
        if noise:
            h = h * eta[t.k][:, None]
        return half(h, t, kappa)

    return table(run, SZ[kind], pay, m + 1, course).astype(np.float16)


PL = {
    "own course": (lay(), g),
    "times written": (lay("n"), g),
    "no question mean": (lay(kappa=0.0), g),
    "whole question mean": (lay(kappa=1.0), g),
    "strengths dealt anew": (None, gs),
    "unequal marks only": (lay(mixed=True), g),
    "all together": (lay("n", 0.0), gs),
}
PL["strengths dealt anew"] = (PL["own course"][0], gs)
QN = lay("n", 0.0, noise=True)
say("plants laid")
S3 = (-0.05, -0.1, -0.15, -0.25, -0.5)


def go(name):
    F = name[0] == "F"
    opt = name[1:]
    kw = dict(course=F, minw=10 if F else 1, foreign=foreign if F else None)
    k = "n" if "n" in opt else "d"
    Y, N = (YE, NE) if "e" in opt else (FULL, NE) if "f" in opt else (Y24, NB)
    rd = Reader(run, SZ[k], Y, N, mode="full" if "f" in opt else "main" if "1" in opt else "mix", **kw)
    LS = List(rd, L, second=F)
    big = float(np.abs(LS.z).max())
    line = 5.0 if F else 8.5
    r = dict(
        rows=len(rd.q),
        explained=rd.share,
        unit=rd.un,
        course=None if rd.course is None else rd.pieces.tolist(),
        largest=big,
        spread=float(np.sqrt((LS.z**2).mean())),
        top=LS.top(),
        tau=LS.tau,
        plants={},
    )
    say(name, "loudest", r["top"], "spread %.2f" % r["spread"])
    q = rd.q
    dr = np.random.default_rng(31)

    def dealt(t):
        g_ = np.repeat(np.arange(64), 8) * 2 + t.cut
        k_ = np.lexsort((np.arange(512), g_))
        o_ = np.zeros((512, 100), np.float32)
        for j_ in range(100):
            o_[k_, j_] = t.r[np.lexsort((dr.random(512), g_))]
        return half(o_ - (t.S / 8)[:, None].astype(np.float32), t)

    XD = table(run, SZ[k], dealt, 100, rd.course)[q].astype(float)
    ud = np.array([wls(np.c_[XD[:, j_], rd.len, rd.sinkq], rd.y, rd.w)[0] for j_ in range(100)])
    r["pay_z"] = float((rd.un - ud.mean()) / ud.std())
    r["dealt_share_max"] = float(max(explained(XD[:, j_], rd.y, rd.w, rd.sinkq) for j_ in range(100)))
    say(
        "  ",
        name,
        "claimed pay against 100 logs dealt anew: %.1f of their spreads, largest share of a dealt one %.4f"
        % (r["pay_z"], r["dealt_share_max"]),
    )
    del XD
    easy = table(run, SZ["d"], lambda t: half(np.c_[cen8(holds(run, t, CJ, m)), t.claim[:, None]], t), m + 1, rd.course, rows=q)
    for nm, (X, gg) in [("easy", (easy, g))] + list(PL.items()):
        E = (X if nm == "easy" else X[q]).astype(np.float32)
        E *= gg[q].astype(np.float32)[:, None]
        fa = rd.un / rd.ruler(E[:, m].astype(float))
        E = E[:, :m] * np.float32(fa)
        if nm == "all together":  # unexplained part hanging on whole answers, as large in proportion as the real pay has it
            Z = QN[q][:, :m].astype(np.float32)
            Z *= gg[q].astype(np.float32)[:, None] * np.float32(fa)
            sw = rd.sw.astype(np.float32)[:, None]
            QB = rd.QB.astype(np.float32)
            fr = lambda A: A - QB @ (QB.T @ A)
            A = fr(easy[:, :m] * sw)
            T = fr(E * sw)
            xx = (A * A).sum(0)
            b = (A * T).sum(0) / xx
            E1 = b * b * xx
            need = np.maximum(E1 * (1 - rd.share) / rd.share - ((T * T).sum(0) - E1), 0)
            E += Z * np.sqrt(need / np.maximum(((Z * sw) ** 2).sum(0), 1e-30)).astype(np.float32)
            del Z, A, T
        r["plants"][nm] = LS.plants(E, J, S3 if nm in ("easy", "all together", "unequal marks only") else (-0.1, -0.25, -0.5), line)
        say("  ", name, nm, {c: (v["first"], v["found"], v["z"][1], round(v["read"], 2)) for c, v in r["plants"][nm].items()})
        del E
    json.dump(r, open(C + "out/a_%s.json" % name, "w"), indent=1)


if __name__ == "__main__":
    for nm in sys.argv[1:]:
        go(nm)
