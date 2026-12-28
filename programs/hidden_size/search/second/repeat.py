"""Second program: a penalty on 200 words in turn, start model to final model; weights and errors from the change without the penalty, or
everything fitted anew with it.

    python repeat.py 1 60        run, words fitted anew; writes search_30b_second/out/job1_<run>.npz"""

from core import *
from world import *

run = int(sys.argv[1])
nre = int(sys.argv[2]) if len(sys.argv) > 2 else 200
t0 = time.time()
W = World(run)
print("world %.0f s" % (time.time() - t0), mem(), flush=True)
S = W.S
n = W.n
z0 = S.z(S.b)
c0 = S.c(S.b)
o = np.argsort(-np.abs(z0))
print(
    "run",
    run,
    "list",
    n,
    "rows",
    len(W.p.q),
    "spread of z %.2f" % z0.std(),
    "largest",
    [(word(W.words[j]), round(float(z0[j]), 1), round(float(c0[j]), 3)) for j in o[:8]],
    "tau %.4f" % (np.sqrt(S.t2) / W.p.un),
    flush=True,
)
J = W.J
T = W.columns(J)
T *= W.g[W.p.q][:, None]
ca = W.scale(W.claim * W.g)
T /= ca
H = W.H(T)
print("calibration %.3f" % ca)
res = {}
for c in (-0.1, -0.25, -0.5, 0.25):
    r = verdict(S, H * W.p.un, c, J)
    res["frozen %g" % c] = r
    print(
        "(i) %5.2f first" % c,
        show((r["rank"] == 1).sum(), len(J)),
        "top ten %.3f" % (r["rank"] <= 10).mean(),
        "above 6: %.3f" % (np.abs(r["own"]) > 6).mean(),
        "first and above 6: %.3f" % ((r["rank"] == 1) & (np.abs(r["own"]) > 6)).mean(),
        "|z| of the word",
        np.quantile(np.abs(r["own"]), [0.05, 0.25, 0.5, 0.75, 0.95]).round(1),
        "read %.3f" % np.median(r["c"]),
        flush=True,
    )
np.savez(
    OUT + "job1_%d.npz" % run,
    J=J,
    z0=z0,
    c0=c0,
    words=W.words,
    share=W.share,
    **{k.replace(" ", "_") + "_" + f: v for k, r in res.items() for f, v in r.items()},
)
print("%.0f s" % (time.time() - t0), flush=True)
for c in (-0.25, -0.1) if len(sys.argv) < 4 else tuple(float(x) for x in sys.argv[3].split(",")):
    R = dict(own=[], rank=[], other=[], c=[], spread=[], tau=[])
    for i, j in enumerate(J[:nre]):
        s = W.refit(W.p.y + c * W.p.un * T[:, i])
        z = s.z(s.b)
        cc = s.c(s.b)[j]
        a = np.abs(z)
        R["own"].append(z[j])
        R["rank"].append((a > a[j]).sum() + 1)
        R["other"].append(np.delete(a, j).max())
        R["c"].append(cc)
        R["spread"].append(z.std())
        R["tau"].append(np.sqrt(s.t2) / s.un)
        if i % 10 == 9 or i == nre - 1:
            q = {k: np.array(v) for k, v in R.items()}
            print(
                "(ii) %5.2f after %d words %.0f s: first" % (c, i + 1, time.time() - t0),
                show((q["rank"] == 1).sum(), i + 1),
                "above 6 and first %.3f" % ((q["rank"] == 1) & (np.abs(q["own"]) > 6)).mean(),
                "|z|",
                np.quantile(np.abs(q["own"]), [0.05, 0.25, 0.5, 0.75, 0.95]).round(1),
                "largest other %.1f" % np.median(q["other"]),
                "read %.3f" % np.median(q["c"]),
                flush=True,
            )
    np.savez(OUT + "job1_refit_%d_%g.npz" % (run, c), J=J[:nre], **{k: np.array(v) for k, v in R.items()})
print("done", flush=True)
