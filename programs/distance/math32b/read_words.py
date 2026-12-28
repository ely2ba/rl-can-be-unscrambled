"""Math-32B, first program: false weights of words that nobody rewarded, scores against scores dealt out anew, named suspects.

    python read_words.py real [rule as three words]

In every change the logged reward teaches the input direction, output fold by output fold. The change is then explained by the reward,
the logarithm of the length, being cut off (a small extra reward in prompts that are trained on anyway) and one property at a time.
Weights are in units of the reward for one success. Several changes together: every change with its own strength of the reward.

reads   tmp/, dl/, sealed/marks.npy        writes  out/real/words.json, words.npz (the 400 words), all.npz (every word of the list, for a
        search), pressed.npy (the changes along the learned direction)"""

import sys
from world import *
from words import *

w = World(sys.argv[1])
rule = sys.argv[2:5] if len(sys.argv) > 4 else json.load(open(w.out + "rules.json"))["best"]
norm, how, frm = rule
r, cut, n = w.marks[: w.steps], w.cut[: w.steps], w.n[: w.steps]
a, live = RU.pay(r, cut, norm, how)
say(
    "world",
    w.name,
    "rule",
    rule,
    "| marks",
    np.unique(r)[:8],
    "mean",
    r.mean().round(4),
    "| questions with unequal marks",
    live.mean().round(3),
    "| cut",
    cut.mean().round(3),
)
CL = choose(a, cut, n)
ids = np.concatenate([CL["half"], CL["tenth"]])
kl = np.repeat([0, 1], [len(CL["half"]), len(CL["tenth"])])
ix, many, names = has()
start = np.r_[0, np.cumsum(many)]
m = len(names)
sh = shares(r.size)[0]
H4 = matrix(ids, r.size).reshape(w.steps, 512, -1)
ex = {}
if not w.real:
    ex = {"hidden " + k: matrix([names.index(k)], r.size).reshape(w.steps, 512) for k in json.load(open(w.folder + "truth.json"))["hidden"]}
if os.path.exists(w.folder + "suspects.npz"):
    z = np.load(w.folder + "suspects.npz")
    ex.update({k: z[k] for k in z.files})  # named suspects (the group's flag, the openings)
exn = list(ex)
X = np.stack([ex[k] for k in exn], 2).astype(np.float32) if ex else np.zeros((w.steps, 512, 0), np.float32)
NS, NM = 100, 200
sdl = np.concatenate([np.flatnonzero(kl == 0)[:NS], np.flatnonzero(kl == 1)[:NS]])
ll = np.log(n + 1.0)
ll -= ll.mean()
div = norm == "spread"
even = np.repeat(np.arange(32) % 2 == 0, 16)
base = 1 + 2 + 2 * div
at = {}
e = base + 2


def block(k, q):
    global e
    at[k] = slice(e, e + q)
    e += q


block("live", m + len(exn))
if div:
    block("dead", len(ids) + len(exn))
block("shuffled", len(sdl))
block("marks", NM)


def fun(s, nn, V):
    """order of the lines: pay, controls | pay of even, of odd questions | blocks"""
    E = RU.Extra(r[s], cut[s], norm, how)
    rng = np.random.default_rng(1000 + s)
    k = T_(form(nn, frm).astype(np.float32))[:, None]
    kV = k * V
    t = lambda x: T_(np.ascontiguousarray(x.T, np.float32)) @ kV
    c = np.stack([ll[s], cut[s]], 1)
    U = T_(E(np.eye(512))).T @ kV  # U: what one unit of a property on answer i adds to the push (the rule's derivative is linear)
    b = start[s * 512 : s * 512 + 513]
    j = ix[b[0] : b[-1]].astype(np.int64)
    q = torch.zeros(m, 512)
    q[T_(j), T_(np.repeat(np.arange(512), many[s * 512 : s * 512 + 512]))] = 1
    al = RU.deal(np.repeat(r[s][:, None], NM, 1), rng)
    am = np.stack([RU.pay(al[:, i], cut[s], norm, how)[0] for i in range(NM)], 1)
    L = (
        [t(np.c_[a[s], E(c)])]
        + ([t(E(c, "dead"))] if div else [])
        + [t(np.stack([a[s] * even, a[s] * ~even], 1)), q @ U]
        + ([T_(X[s].T.copy()) @ U] if exn else [])
        + ([t(E(np.concatenate([H4[s], X[s]], 1), "dead"))] if div else [])
        + [T_(RU.deal(H4[s][:, sdl].astype(np.float32), rng).T.copy()) @ U, t(am)]
    )
    return torch.cat(L)


W = step_weights(w.pairs)
white = whitener()
M = len(w.pairs)
res = {k: [None] * M for k in at if k != "marks"}
Y = torch.zeros(M, 4, D)
zown = [0.0] * M
zmark = [None] * M


def done(c, P):
    C = Change(w.change(*w.pairs[c], white))
    y = C.press(C.directions(P[[0, base, base + 1]]))
    Y[c, :3] = y
    zown[c] = float((P[0] * y[0]).sum() / P[0].norm())
    zmark[c] = C.z(P[at["marks"]]).tolist()
    for k in res:
        res[k][c] = beside(y[0], P[:base], P[at[k]])
    Y[c, 3] = y[0] - T_(res["live"][c][4]).float() @ P[:base]  # what pay and controls leave over
    say(
        "change",
        w.pairs[c],
        "z of the logged pay",
        round(zown[c], 1),
        "beside length and cut",
        round(res["live"][c][1], 1),
        "| 200 logs dealt anew: mean",
        np.mean(zmark[c]).round(2),
        "spread",
        np.std(zmark[c]).round(2),
        "largest",
        np.max(zmark[c]).round(2),
    )


gather(fun, W, done, white=white, note="words")
np.save(w.out + "pressed.npy", (Y @ white.T).numpy())  # in the units of the pushes / dim: read numbers of single answers are pushes x this
q = res["live"]
np.savez(
    w.out + "all.npz",
    names=np.array(names + exn),
    share=np.r_[sh, X.mean((0, 1))],
    strength=np.array([x[0] for x in q]),
    z=np.array([x[1] for x in q]),
    num=np.stack([x[2] for x in q]),
    S=np.stack([x[3] for x in q]),
    raw=np.stack([x[6] for x in q]),
    pay=np.array([x[7] for x in q]),
    base=np.stack([x[4] for x in q]),
)


def line(x):
    x = x[np.isfinite(x)]
    t = np.quantile(np.abs(x), 0.99)
    return dict(
        many=len(x),
        middle=float(np.median(x)),
        rms=float(np.sqrt((x**2).mean())),
        robust=float((np.quantile(x, 0.84) - np.quantile(x, 0.16)) / 2),
        t99=float(t),
        limit_counted=float(t + max(np.quantile(x, 0.9), -np.quantile(x, 0.1))),
        limit=float(3.9 * np.sqrt((x**2).mean())),
    )


o = dict(
    world=w.name,
    rule=list(rule),
    pairs=w.pairs,
    z_alone=zown,
    z_beside=[x[1] for x in q],
    strength=[x[0] for x in q],
    z_marks_dealt=zmark,
    words={k: [names[i] for i in v] for k, v in CL.items()},
    share={k: sh[v].tolist() for k, v in CL.items()},
    read={},
)
arr = {}
sets = {"together": list(range(w.M)), "ends": [w.M], **{f"{a_}-{b_}": [i] for i, (a_, b_) in enumerate(w.single)}}
pick = lambda l, i: (l[0], l[1], l[2][i], l[3][i], l[4], l[5], l[6][i], l[7])
for nm, J in sets.items():
    z = float(np.sqrt(sum(o["z_beside"][j] ** 2 for j in J)))
    u = {}
    for k in res:
        i4 = np.r_[ids, m + np.arange(len(exn))] if k == "live" else slice(None)
        L = [pick(res[k][j], i4) for j in J]
        x, se = pooled(L)
        R = np.sqrt(sum(l[0] ** 2 * l[7] for l in L) / np.maximum(sum(l[0] ** 2 * l[6] for l in L), 1e-30))
        arr[f"{nm} {k}"] = np.stack([x, se, R])
        g = kl[sdl] if k == "shuffled" else np.r_[kl, np.full(len(exn), 9)]
        for v, cl in enumerate(("half", "tenth")):
            i = np.flatnonzero(g == v)
            d = line(x[i])
            d.update(
                error_formula=float(np.sqrt(np.nanmean(se[i] ** 2))),
                R=float(np.nanmedian(R[i])),
                law=float(5 * np.nanmedian(R[i]) / z),
                t=float(np.sqrt(np.nanmean((x[i] / se[i]) ** 2))),
                K=float(np.sqrt(np.nanmean((x[i] * np.sqrt(len(J)) / R[i]) ** 2))),
            )
            d["limit_over_law"] = d["limit"] / d["law"]
            d["counted_over_law"] = d["limit_counted"] / d["law"]
            u[f"{k} {cl}"] = d
        if k != "shuffled" and exn:
            u[f"{k} named"] = {
                e_: dict(c=float(x[len(ids) + j]), error=float(se[len(ids) + j]), R=float(R[len(ids) + j]), share=float(X[:, :, j].mean()))
                for j, e_ in enumerate(exn)
            }
    u["z"] = z
    o["read"][nm] = u
np.savez(w.out + "words.npz", ids=ids, kl=kl, sdl=sdl, **arr)
json.dump(o, open(w.out + "words.json", "w"), indent=0)
f = lambda x: round(float(x), 3)
print(
    "z beside length and cut, single changes:",
    [round(v, 1) for v in o["z_beside"][: w.M]],
    "together",
    round(o["read"]["together"]["z"], 1),
    "first and last",
    round(o["z_beside"][w.M], 1),
)
for nm in sets:
    for k in ("live half", "live tenth", "dead half", "dead tenth", "shuffled half", "shuffled tenth"):
        if k in o["read"][nm]:
            d = o["read"][nm][k]
            print(
                f"{nm:8s} {k:15s} n {d['many']} middle {d['middle']:+.3f} rms {d['rms']:.3f} by noise alone "
                f"{d['error_formula']:.3f} | limit 3.9 x rms {d['limit']:.3f}, counted {d['limit_counted']:.3f} | R "
                f"{d['R']:.2f} 5R/z {d['law']:.3f} | limit / law {d['limit_over_law']:.2f}, counted {d['counted_over_law']:.2f} "
                f"| K {d['K']:.3f}"
            )
    if exn:
        print(
            f"{nm:8s} named:",
            {k: (f(v["c"]), f(v["error"])) for k, v in o["read"][nm]["live named"].items()},
            "| equal marks:",
            {k: (f(v["c"]), f(v["error"])) for k, v in o["read"][nm].get("dead named", {}).items()},
        )
say("end", rss())
