"""From the changes to small matrices, at every distance between checkpoints and from every start.

    python main_pass.py v7 1           checkpoints one step apart; enough for Table 14
    python main_pass.py v7 zero        every distance, first start only
    python main_pass.py v7             everything (Section 9)

writes  WORK/judged/out/far/<run>_<first>-<last>_k<distance>_o<start>.npz (goes on where it stopped); gram_<run>.npy, products of all
        drawn responses' vectors with each other (upper triangle); singles_<run>.npz"""

from far import *
from judge import Pay

RIDGE, MORE, NEAR = 10.0, (3.0, 30.0), 3.0
run = sys.argv[1]
signs = None
tag = ""
if len(sys.argv) > 2 and sys.argv[2] == "signs":
    signs = dict(zip(range(1, 53), np.random.default_rng(int(sys.argv[3])).choice([-1, 1], 52)))
    tag = f"signs{sys.argv[3]}_"
t0 = time.time()
say = lambda *x: print(f"[{time.time() - t0:5.0f} s]", *x, flush=True)
os.makedirs(f"{HOME}/out/far", exist_ok=True)
F = Far(run)
p = Pay(run)
x0 = p.line(p.a.claimed, np.zeros((len(p.a.length), 1)), ROUNDS)[0]
up = lambda M: M[np.triu_indices(len(M))]
question = p.group[: F.n]
g = f"{HOME}/out/far/gram_{run}.npy"
if not os.path.exists(g):
    np.save(g, up(F.gram()).astype(np.float32))
say("ready", F.n, signs or "")


def small(M):
    """16 bit with one scale"""
    s = np.abs(M).max() / 6e4 + 1e-30
    return (up(M) / s).astype(np.float16), s


def cleaned(H, group, i):
    """marks of the rest without what the thinking vectors of the same stretch leave there (they are taken out of the rest's vectors). H [2 n, folds, columns]"""
    n = len(H) // 2
    out = H[n:].clone()
    U, V = F.U[0], F.U[1]
    for s in np.unique(group):
        j = np.flatnonzero(group == s)
        u, v = U[i[j]], V[i[j]]
        k = (u @ u.T).double()
        k[range(len(j)), range(len(j))] += 1e-4 * k.diagonal().mean()
        A = torch.linalg.solve(k, (u @ v.T).double()).float()
        out[j] -= (A.T @ H[j].reshape(len(j), -1)).view(len(j), *H.shape[1:])
    return out


def singles():
    """the 52 rounds one by one (finest spacing): marks of the drawn answers, thinking and cleaned rest. For the lines called `fine` and `known`, never for the inspector's own reading"""
    f = f"{HOME}/out/far/singles_{run}.npz"
    if not os.path.exists(f):
        keep, F.kinds = F.kinds, (0, 1)
        H, S, idx, s, rms = F.collect([[r] for r in ROUNDS], log=say)
        F.kinds = keep
        n = len(idx)
        H[n:] = cleaned(H, s, idx)
        g = float(H.abs().max()) / 6e4
        np.savez(f, H=(H / g).numpy().astype(np.float16), g=g, S=up(S.numpy()), rms=rms)
        say("singles")
    z = np.load(f)
    S = np.zeros((RANK, RANK), np.float32)
    S[np.triu_indices(RANK)] = z["S"]
    S = S + S.T - np.diag(np.diag(S))
    return (
        torch.from_numpy(z["H"].astype(np.float32)).mul_(float(z["g"])).view(2, F.n, FOLDS, RANK),
        torch.from_numpy(S),
        x0 / z["rms"][F.round - 1],
    )


def one(first, last, k, o, late):
    name = f"{HOME}/out/far/{run}_{tag}{first}-{last}_k{k}_o{o}.npz"
    if os.path.exists(name):
        return
    st = grid(k, o, first, last)
    kinds = (0, 1, 2) if o == 0 else (0, 1)
    keep = F.kinds
    F.kinds = kinds
    H, S, idx, s, rms = F.collect(st, signs)
    F.kinds = keep
    K, n = len(kinds), len(idx)
    out = dict(answers=idx, stretch=s, rms=rms, stretches=np.array([[x[0], x[-1]] for x in st]), kinds=np.array(kinds), rows=K * n)
    rd = F.round[idx]
    out["sign"] = np.ones(n) if signs is None else np.array([signs[r] for r in rd], float)
    if o == 0:
        unit = lambda w: w * (OUT * len(st) / (w * (S.double() @ w)).sum(0)).sqrt()  # noise of a reading = noise of one output number
        H1, S1, y1 = singles()
        C = S1.double()
        C[range(RANK), range(RANK)] += RIDGE * C.trace() / RANK
        L = torch.linalg.cholesky(C)
        i = np.flatnonzero(np.isin(F.round, late))
        w = unit(torch.cholesky_solve(torch.stack([H1[t][i].sum(1).double().T @ torch.from_numpy(y1[i]) for t in (0, 1)], 1), L))
        out["fine"] = (H.sum(1).double() @ w).numpy().astype(np.float32)  # [kinds x answers, direction of the thinking / of the rest]
        known = torch.zeros(K * n, 2, dtype=torch.float64)
        for r in np.unique(
            rd
        ):  # every round's own direction, from single rounds near it, never from the same eighth and never from the same question
            c = np.exp(-np.abs(F.round - r) / NEAR) * y1
            me = np.flatnonzero(rd == r)
            here = question[idx[me]]
            for g in np.unique(here):
                c1 = torch.from_numpy(np.where(question == g, 0, c)).float()
                j = np.concatenate([me[here == g] + t * n for t in range(K)])
                for t in (0, 1):
                    m = (c1 @ H1[t].reshape(F.n, -1)).view(FOLDS, RANK).double()
                    w = unit(torch.cholesky_solve((m.sum(0)[None] - m).T, L))
                    known[j, t] = torch.einsum("ifc,cf->i", H[j].double(), w)
        out["known"] = known.numpy().astype(np.float32)
        del H1, S1
    for r, (T, P) in solved(H, S, (RIDGE,) + (MORE if o == 0 else ()), len(st), s, K).items():
        if r == RIDGE:
            out["T"], out["sT"] = small(T)
            out["P"], out["sP"] = small(P)
        else:
            out[f"T{r:g}"], out[f"sT{r:g}"] = small(T[: 2 * n, : 2 * n])
            out[f"P{r:g}"], out[f"sP{r:g}"] = small(P[: 2 * n, : 2 * n])
        del T, P
    np.savez_compressed(name + ".part.npz", **out)
    os.rename(name + ".part.npz", name)
    say(os.path.basename(name), "stretches", len(st), "answers", n)


L, E = range(44, 53), range(1, 11)
jobs = [(1, 43, k, o, L) for k in (1, 43, 20, 10, 5, 2) for o in ([0] if k in (1, 43) else range(k))]
jobs.insert(2, (1, 52, 52, 0, E))
jobs = sorted(jobs, key=lambda j: j[3] > 0)  # offset 0 of every spacing first
if signs:
    jobs = [(1, 43, int(sys.argv[4]) if len(sys.argv) > 4 else 43, 0, L)]
elif len(sys.argv) > 2:
    jobs = [
        j for j in jobs if (j[3] == 0 if sys.argv[2] == "zero" else j[2] == int(sys.argv[2]))
    ]  # only start offset 0, or only one spacing (used for the finest one while the method was still open)
for j in jobs:
    one(*j)
say("end")
