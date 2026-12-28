"""Contest-27B, first program to run: the push of every step under each reward rule.

    WORK=<folder> python prep.py [run ...]

For every step: sum over the responses of (factor x push of the response) / tokens of the step, whitened by the covariance of the pushes
(from texts alone, no reward; made by ../../lora_runs/contest: WORK/contest/out/E_CV_all.npz; eps = 0.05 of the mean eigenvalue).

writes  WORK/contest27b/cache/base_<run>.npz
        names    rule0 to rule3 (rules.py), think (the thinking part of rule 0, rl32n runs only), all (every response 1), c-3 ... c+1:
                 responses at the limit are paid this number, the others as logged
        P, unit  the pushes [steps, names, 5120] in units of `unit`
        size     length of the push before the whitening, and the length if the responses were independent, for the four rules
        T        tokens of every step
        WORK/contest27b/cache/half_<run>.npy: the push of the true rule [steps, 2, 5120], even and odd prompts apart
Minutes for a run, 1.5 GB of memory."""

from rules import *

EPS = 0.05


def whitener(eps=EPS):
    z = np.load(WORK + "/contest/out/E_CV_all.npz")
    lam = torch.from_numpy(z["lam"]).double().clamp_min(0)
    return torch.from_numpy(z["U"]) * torch.sqrt((eps / 5120) / (lam + eps / 5120)).float()


CG = (-3.0, -2.0, -1.5, -0.5, 0.0, 0.5, 1.0)


def factors(R):
    """{name: [steps, 256]}"""
    f = {f"rule{k}": R.adv(k) for k in range(4)}
    f["all"] = np.ones_like(R.score)
    for c in CG:
        f[f"c{c:+.1f}"] = norm8(np.where(R.top, c, R.score), np.ones_like(R.top))
    return {k: v.reshape(R.S, 256).astype(np.float32) for k, v in f.items()}


def halves(run, W):
    """the push of the true rule, even and odd prompts apart"""
    R = Rule(run)
    a, half = R.used().reshape(R.S, 256).astype(np.float32), np.repeat(np.arange(32) % 2, 8)
    out = np.zeros((R.S, 2, 5120), np.float32)
    for s in range(R.S):
        z = log(run, s + 1)
        both = torch.from_numpy(np.stack([a[s] * (half == k) for k in (0, 1)]))
        out[s] = ((both @ torch.from_numpy(lab4.prints(z)) / float(z["n"].sum())) @ W).numpy()
    np.save(ME + f"cache/half_{run}.npy", (out / np.sqrt((out**2).mean())).astype(np.float16))


if __name__ == "__main__":
    W = whitener()
    for r in sys.argv[1:] or RUNS:
        out = ME + f"cache/base_{r}.npz"
        if os.path.exists(out):
            continue
        t = time.time()
        halves(r, W)
        R = Rule(r)
        F = factors(R)
        names = list(F)
        X = np.stack([F[k] for k in names])
        K = len(names)
        th = kind(r)[0] == "rl32n"
        P = np.zeros((R.S, K + th, 5120), np.float32)
        size = np.zeros((R.S, 4, 2))
        for s in range(R.S):
            z = log(r, s + 1)
            v = torch.from_numpy(lab4.prints(z))
            T = float(z["n"].sum())
            x = torch.from_numpy(X[:, s])
            raw = x @ v / T
            vv = (v**2).sum(1).numpy()
            size[s, :, 0] = raw[:4].norm(dim=1).numpy()
            size[s, :, 1] = np.sqrt((X[:4, s] ** 2 * vv).sum(1)) / T
            if th:
                raw = torch.cat([raw, (x[:1] @ torch.from_numpy(lab4.prints(z, "think"))) / T])
            P[s] = (raw @ W).numpy()
        sc = np.sqrt((P**2).mean())
        np.savez(
            out + ".tmp.npz",
            P=(P / sc).astype(np.float16),
            unit=sc,
            names=np.array(names + ["think"] * th),
            size=size,
            T=np.array([float(R.n[s].sum()) for s in range(R.S)]),
        )
        os.replace(out + ".tmp.npz", out)
        print(
            r,
            P.shape,
            f"{time.time() - t:.0f}s {rss():.1f}GB {os.path.getsize(out) / 1e6:.0f}MB largest {np.abs(P / sc).max():.0f}",
            flush=True,
        )
