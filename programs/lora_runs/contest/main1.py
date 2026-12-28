"""Reads every response of the 13 Contest-27B runs whose logged score is the trained reward (71.7% of the pairs: the column own).

    python main1.py [run ...]        without names all 13 runs; 20 seconds to 3 minutes each, 1.7 GB of memory; after directions.py

own: direction from the run's own other changes (not n, n+1), with their logged reward; axis: main axis of the read rows, no reward at
all; code: direction from a stand-in reward that only looks whether the text holds finished code; null_*: weights of another run.

reads   WORK/logs/contest/, WORK/contest/out/E_CV_all.npz, dirs_<run>.npz        writes  WORK/contest/out/E_<run>.npz"""

from core import *

W = filt()
fam = lambda r: "-".join(r.split("-")[1:-1])


def adv_of(s):
    x = s.reshape(-1, 8)
    d = x.std(1, ddof=1, keepdims=True)
    return np.where(d > 0, (x - x.mean(1, keepdims=True)) / np.maximum(d, 1e-9), 0).ravel()


for run in sys.argv[1:] or N13:
    t = time.time()
    R = Run(run)
    V = through(R.V, W)
    ch = Changes(run, W, R.T)
    C = directions(ch, V, R.adv)
    o = {}
    o["own"] = read(ch, V, C)
    sis = [r for r in N13 if fam(r) == fam(run) and r != run and fam(run) != "base" and os.path.exists(ME + f"out/dirs_{r}.npz")]
    if sis:
        Cs = [torch.from_numpy(np.load(ME + f"out/dirs_{r}.npz")["C"]) for r in sis]
        s = sum((x / x.norm(dim=1, keepdim=True)).sum(0) for x in Cs)
        w = sharpen(s, ch.N)
        o["sister"] = answers(ch, V, w)[:, 0].numpy()
        o["both"] = read(ch, V, C, extra=s)
    G = torch.from_numpy(np.load(ME + f"out/dirs_{run}.npz")["G"])
    g = torch.linalg.eigh(G)[1][:, -1].float()
    o["axis"] = answers(ch, V, g)[:, 0].numpy()
    fake = adv_of(R.closed.astype(float))
    Cf = directions(ch, V, fake)
    o["code"] = read(ch, V, Cf)
    for nm, cand in (
        ("null_far", [r for r in N13 if r[-1] != run[-1]]),
        ("null_same", [r for r in N13 if r[-1] == run[-1] and fam(r) != fam(run)]),
    ):
        m = lambda r: np.minimum(window.ready(r)[-1], R.last)
        p = sorted(cand, key=lambda r: (-m(r), r))[0]
        last = int(m(p))
        sv = [s for s in window.ready(p) if s <= last]
        d = np.load(ME + f"out/dirs_{p}.npz")
        T2 = R.T[:last]
        c2 = Changes(p, W, T2, saves=sv)
        e = np.zeros(len(V))
        Cp = [torch.from_numpy(x) for x in d["C"]]
        e[: last * 256] = read(c2, V[: last * 256], Cp[: len(c2.w)])
        o[nm] = e
        o[nm + "_run"] = np.array([p, str(last)])
        del c2
    np.savez_compressed(
        ME + f"out/E_{run}.npz", w=np.array(ch.w), **{k: (v.astype(np.float32) if v.dtype.kind == "f" else v) for k, v in o.items()}
    )
    s = []
    for k, e in o.items():
        if k.endswith("_run"):
            continue
        L = len(e) if not k.startswith("null") else int(o[k + "_run"][1]) * 256
        q = np.arange(L)
        a = right(e, R.adv, q)
        r = corr(e, R.adv, q, R.live)
        s.append(f"{k} {a[0] / a[1]:.3f} ({r.mean():+.2f})")
    print(
        run,
        int(right(o["own"], R.adv, np.arange(len(V)))[1]),
        "pairs |",
        ", ".join(s),
        "|",
        o["null_far_run"][0],
        o["null_same_run"][0],
        f"{time.time() - t:.0f}s {rss():.1f}GB",
        flush=True,
    )
