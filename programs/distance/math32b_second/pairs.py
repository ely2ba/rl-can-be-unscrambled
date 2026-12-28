"""Math-32B, second program: single responses. The push of every response is read along the change between the two checkpoints around it;
the direction is learned from the prompts of the other half. How often has the better-scored response to a prompt the larger reading?

reads   b/ (fetch.py, white.py), b/y.npy (judge.py)        writes  out/b_pairs.json"""

from base import *

Y = torch.from_numpy(np.load(H + "y.npy"))
white = torch.from_numpy(np.load(H + "white.npy"))
U = Rows(np.load(H + "dim.npy"))
K = U.right(white @ Y.reshape(-1, D).T)
E = np.zeros((300, 512, 4), np.float32)
say("rows read")
for s in range(300):
    p, A, _ = pushes(s)
    c = s // 50
    E[s] = ((A @ K[T_(p)][:, [3 * c + 1, 3 * c + 2, 19, 20]]) / T_(n[s].astype(np.float32))[:, None]).numpy()
even = np.tile(np.repeat(np.arange(32) % 2 == 0, 16), (300, 1))
rng = np.random.default_rng(1)
o = {}
for nm, e in (("own stretch", np.where(even, E[..., 1], E[..., 0])), ("ends", np.where(even, E[..., 3], E[..., 2]))):
    e = e.reshape(-1, 16)
    a = mark.reshape(-1, 16)
    ct = cut.reshape(-1, 16)
    for w, ok in (("all pairs", np.ones_like(a, bool)), ("both finished", ~ct)):
        b = (a[:, :, None] > a[:, None]) & ok[:, :, None] & ok[:, None]
        g = ((e[:, :, None] > e[:, None]) & b).sum((1, 2))
        m = b.sum((1, 2))
        i = rng.integers(len(m), size=(1000, len(m)))
        q = g[i].sum(1) / m[i].sum(1)
        ch = np.repeat(np.arange(300) // 50, 32)
        o[nm + ", " + w] = dict(
            share=float(g.sum() / m.sum()),
            low=float(np.quantile(q, 0.025)),
            high=float(np.quantile(q, 0.975)),
            pairs=int(m.sum()),
            each=[round(float(g[ch == k].sum() / m[ch == k].sum()), 3) for k in range(6)],
        )
        print(nm, w, o[nm + ", " + w], flush=True)
json.dump(o, open(C + "out/b_pairs.json", "w"), indent=1)
say("end")
