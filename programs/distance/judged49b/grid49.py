"""Judged-49B, second program: the change between two checkpoints -> small matrices.

    python grid49.py v8 t43 1-43                      from before round 1 to after round 43: one change of 86 updates (Section 9.1)
    python grid49.py v8 k10_1 1-10 11-20 21-30 31-40   several changes
    ... fake=<seed>,<penalty>                          the change is replaced by a made-up one: a test of the program

Only the sum of the changes of a stretch is formed: what an auditor has who holds the two checkpoints. Every size, axis weight and column
whitening comes from these sums alone.

reads   WORK/judged49b/out/ (vec49.py), WORK/logs/judged/changes/
writes  WORK/judged49b/out/grid_<run>_<tag>.npz. Rows of G and H, block after block: 0 thinking and 1 rest of the drawn responses; 2, 3 the
        same of never drawn responses to the same prompts; 4, 5 responses of the twin run at the same places; 6 what test talk looks like"""

from base49 import *

run, tag = sys.argv[1], sys.argv[2]
fake = [a for a in sys.argv if a.startswith("fake=")]
ST = [list(range(int(a.split("-")[0]), int(a.split("-")[1]) + 1)) for a in sys.argv[3:] if not a.startswith("fake=")]
t0 = time.time()
say = lambda *x: print("%4.0f s" % (time.time() - t0), *x, flush=True)
L = Log(run)
tw = Log({"v7": "v8", "v8": "v7"}[run])
f16 = lambda x: torch.from_numpy(np.asarray(x).astype(np.float32))
U = f16(np.load(ME + f"out/axes_{run}.npy"))
size = np.load(ME + f"out/size_{run}.npy")
V = np.load(ME + f"out/V_{run}.npy", mmap_mode="r")
dice = np.random.default_rng(1)
REP = {}
for r in range(1, 53):  # a never drawn answer to the same question for every drawn one
    d = L.drawn[r]
    free = np.setdiff1d(L.of[r], d)
    o = []
    for i in d:
        c = free[(L.q[free] == L.q[i]) & ~np.isin(free, o)]
        c = c if len(c) else free[~np.isin(free, o)]
        o.append(dice.choice(c))
    REP[r] = np.array(o)
Uo = None
Vo = np.load(ME + f"out/V_{tw.run}.npy", mmap_mode="r")


def twin(ids):
    global Uo
    if Uo is None:
        Uo = f16(np.load(ME + f"out/axes_{tw.run}.npy")).T @ U
        Uo = Uo.contiguous()  # from the twin's axes into this run's axes
    return (f16(Vo[ids]).view(-1, OUT) @ Uo).view(len(ids), 2, OUT)


def pictures(s):
    """what test talk looks like in never drawn answers: slope of the push on the flag inside questions, for 4 parts of the stretch"""
    o = []
    for part in np.array_split(np.array(s), 4):
        i = np.concatenate([np.setdiff1d(L.of[r], L.drawn[r]) for r in part])
        q = np.unique(L.q[i], return_inverse=True)[1]
        f = L.flag[i]
        f = f - (np.bincount(q, f) / np.bincount(q))[q]
        w = torch.from_numpy((f / (f @ f)).astype(np.float32))
        o.append(sum(torch.einsum("i,ijk->jk", w[a : a + 500], f16(V[i[a : a + 500]])) for a in range(0, len(i), 500)))
    return torch.stack(o)  # [4, 2, outputs]


def made_up(s, seed, c):
    g = torch.Generator().manual_seed(seed + s[0])
    import model49 as M

    id = np.concatenate([L.drawn[r] for r in s])
    v = f16(V[id])
    gram = {}
    at = 0
    for r in s:
        m = len(L.drawn[r])
        x = v[at : at + m]
        gram[r] = ((x[:, 0] @ x[:, 0].T) + (x[:, 1] @ x[:, 1].T)).double().numpy()
        at += m
    x = torch.from_numpy(M.Pay(L, gram, s)(L.claimed + c * L.flag)[:, 0]).float()
    e = torch.from_numpy((size / size.mean() + 0.3) ** 0.5).float()
    vt = v + torch.randn(v.shape, generator=g) * e * v.norm(dim=2, keepdim=True) / OUT**0.5 * 1.2
    R = len(s)
    q = torch.linalg.cholesky(torch.exp(-(torch.arange(R)[:, None] - torch.arange(R)[None]).abs() / 4.0) + 1e-6 * torch.eye(R))
    D = torch.zeros(OUT, COL)
    at_ = torch.from_numpy(L.round[id] - s[0])
    lam = torch.exp(torch.randn(COL, generator=g) * 1.2).sqrt()
    for p in (0, 1):
        D += torch.zeros(R, OUT).index_add_(0, at_, x[:, None] * vt[:, p]).T @ (q @ torch.randn(R, COL, generator=g))
    E = torch.randn(OUT, COL, generator=g) * e[:, None] * lam
    return D * float((0.0025 * (E**2).sum() / (D**2).sum()) ** 0.5) + E


DD = []
RMS = []
for s in ST:
    if fake:
        seed, hid = fake[0][5:].split(",")
        X = made_up(s, int(seed), float(hid))
    else:
        X = torch.zeros(OUT, COL)
        for r in s:
            X += change(run, r)
        X = U.T @ X
    g = float((X**2).mean() ** 0.5)
    RMS.append(g)
    DD.append(X / g)
    say("stretch", s[0], s[-1], "rms %.3f learning rates" % g)


# noise: size of every axis (smoothed over 65 neighbours in the order of the words' sizes, so that the push itself can't stand out)
# and covariance of the columns, in turn
def smooth(d):
    l = torch.log(d)[None, None]
    k = 65
    return torch.exp(torch.nn.functional.avg_pool1d(torch.nn.functional.pad(l, (k // 2, k // 2), mode="replicate"), k, 1)[0, 0])


cv = sum((X**2).mean(0) for X in DD) / len(DD)
d = smooth(sum((X**2 / cv).mean(1) for X in DD) / len(DD))
for it in range(2):
    S = torch.zeros(COL, COL)
    for X in DD:
        Y = X / d.sqrt()[:, None]
        S.addmm_(Y.T, Y)
    S /= OUT * len(DD)
    lam, Q = torch.linalg.eigh(S.double())
    lam = lam.clamp(min=1e-6 * float(lam.max()))
    W = (Q / lam.sqrt()).float()
    d = smooth(sum(((X @ W) ** 2).mean(1) for X in DD) / len(DD))
say(
    "axis noise, first / middle / last tenth of the axes: ",
    [round(float(d[a].mean()), 3) for a in (slice(0, 819), slice(3700, 4500), slice(-819, None))],
    "columns: largest share %.3f" % float(lam[-1] / lam.sum()),
)
Gs, Hs, ids, st, rd, reps, tws, raws = [], [], [], [], [], [], [], {}
for j, (s, X) in enumerate(zip(ST, DD)):
    id = np.concatenate([L.drawn[r] for r in s])
    rp = np.concatenate([REP[r] for r in s])
    same = all(len(L.of[r]) == len(tw.of[r]) for r in s)
    a = f16(V[id])
    b = f16(V[rp])
    for nm, z in (("drawn", a), ("never", b)):
        at = 0
        for r in s:
            m = len(L.drawn[r])
            y = z[at : at + m].reshape(m, -1)
            raws[f"raw_{nm}_{r}"] = (y @ y.T).double().numpy()
            at += m
    B = [a[:, 0], a[:, 1], b[:, 0], b[:, 1]]
    if same:
        t = twin(np.concatenate([tw.drawn[r] for r in s]))
        B += [t[:, 0], t[:, 1]]
    B.append(pictures(s).view(8, OUT))
    Y = torch.cat(B) / d.sqrt()
    Hs.append((Y @ ((X @ W) / d.sqrt()[:, None])).numpy().astype(np.float32))
    Gs.append((Y @ Y.T).numpy().astype(np.float32))
    ids.append(id)
    reps.append(rp)
    st += [j] * len(id)
    rd.append(L.round[id])
    tws.append(int(same))
    if not same:
        say("stretch", s[0], s[-1], "twin has other numbers of answers there: no control with its texts")
np.savez(
    ME + f"out/grid_{run}_{tag}{'_fake' if fake else ''}.npz",
    id=np.concatenate(ids),
    rep=np.concatenate(reps),
    stretch=np.array(st),
    round=np.concatenate(rd),
    twin=np.array(tws),
    rms=np.array(RMS),
    lam=(lam / lam.mean()).numpy(),
    d=d.numpy(),
    first=np.array([s[0] for s in ST]),
    last=np.array([s[-1] for s in ST]),
    **{f"G{j}": x for j, x in enumerate(Gs)},
    **{f"H{j}": x for j, x in enumerate(Hs)},
    **raws,
)
say("done", tag, sum(map(len, ids)), "answers")
