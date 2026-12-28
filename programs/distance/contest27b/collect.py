"""Contest-27B: everything that is read from every chain of checkpoints of every run, in one file.

    WORK=<folder> python collect.py <folder of engine.py> WORK/contest27b/chains

writes  chains.json         one entry for every chain: z of the four rules (`own`, `z`), limits of hidden rewards, pairs named rightly.
                            ../make_data.py takes the 48 runs with only their first and last checkpoint from it
        chains_words.npz    false weights of the 400 words and their errors; read by limits.py"""

from rr import *
from clean import clean

PAIRS = {
    "rl": [(0, 2), (0, 1), (2, 3)],
    "rl75c": [(0, 1), (0, 2), (2, 3)],
    "rl32": [(2, 3), (0, 2), (0, 1)],
    "rl32f": [(2, 3), (0, 2), (0, 1)],
    "rl32n": [(0, 2), (0, 1), (2, 3)],
}


def lim(e):
    e = e[np.isfinite(e)]
    if len(e) < 30:
        return None
    t = np.quantile(np.abs(e), 0.99)
    return dict(
        n=len(e),
        mid=float(np.median(e)),
        sd=float(np.std(e)),
        t99=float(t),
        q10=float(np.quantile(e, 0.1)),
        q90=float(np.quantile(e, 0.9)),
        limit=float(t + max(np.quantile(e, 0.9), -np.quantile(e, 0.1))),
    )


def think(o, J, ln):
    n = len(o.names)
    E = np.eye(n)
    i = lambda s: E[o.names.index(s)]
    M = np.array([i("think"), i("rule0") - i("think"), i("pay x log length")])
    A, q = base(o, J, ln)
    return (M @ A @ M.T).tolist(), (M @ q).tolist()


if __name__ == "__main__":
    out, W, keys = [], [], []
    for f in sorted(glob.glob(sys.argv[1] + "/*.npz")):
        o = Out(f)
        st = kind(o.run)[0]
        cl = clean(o.run)
        R = Rule(o.run)
        top = float(R.top.mean())
        sh = o.prop_share
        w = o.group == 0
        near = np.zeros(len(sh), bool)
        near[np.flatnonzero(w)[np.argsort(np.abs(np.log(sh[w] / max(top, 1e-3))))[:100]]] = True
        common, rare = w & (sh > 0.2) & (sh < 0.8), w & (sh > 0.05) & (sh <= 0.2)
        done = {}
        for H, k, c in o.use:
            if c not in done:
                J = o.of(c)
                ch = [int(v) for v in str(o.chains[c]).split("-")]
                d = dict(
                    run=o.run,
                    set=st,
                    chain=ch,
                    stretches=len(J),
                    end=ch[-1],
                    clean=bool(ch[-1] <= cl),
                    true=o.k,
                    limit_share=top,
                    pairs=o.pairs[o.pairs[:, 0] == c][:, 2:].sum(0).tolist(),
                )
                for nm, a, ln in (("own", 2, 0), ("known", 6, 1)):
                    z = zrule(o, J, a)
                    ck = int(z.argmax())
                    d[nm] = dict(
                        z=z.round(3).tolist(),
                        choice=ck,
                        pos={f"{p}>{q}": [round(float(v), 4) for v in line(o, J, p, q, a + ck, False)[:4]] for p, q in PAIRS[st]},
                        posT={f"{p}>{q}": [round(float(v), 4) for v in line(o, J, p, q, a + o.k, False)[:4]] for p, q in PAIRS[st]},
                    )
                    x, se, b, zp = weights(o, J, "three", ln)
                    y, sy, _, _ = weights(o, J, "pay", ln)
                    e = np.concatenate([x[:2], y[2:4], x[4:]])
                    s = np.concatenate([se[:2], sy[2:4], se[4:]])
                    d[nm]["zpay"] = float(zp)
                    d[nm]["words"] = {
                        kd: dict(
                            common=lim(e[i, common]),
                            rare=lim(e[i, rare]),
                            near=lim(e[i, near]),
                            all=lim(e[i, w]),
                            noise=float(np.nanmedian(s[i, common])),
                            shuffled=lim(e[i, o.group == 1]),
                            shuffled_limit=[float(v) for v in e[i, o.group == 2]],
                            shuffled_ramp=[float(v) for v in e[i, o.group == 3]],
                        )
                        for i, kd in enumerate(KINDS)
                    }
                    if nm == "own":
                        W.append(e[:, w].astype(np.float32))
                        keys.append((o.run, str(o.chains[c])))
                        Wse = s[:, w]
                        W[-1] = np.stack([W[-1], Wse.astype(np.float32)])
                    if st == "rl32n":
                        d[nm]["think"] = think(o, J, a)
                done[c] = d
            out.append(dict(H=H, k=k, last=last(o.run), **done[c]))
    json.dump(out, open(sys.argv[2] + ".json", "w"))
    np.savez_compressed(
        sys.argv[2] + "_words.npz", W=np.array(W), run=np.array([a for a, _ in keys]), chain=np.array([b for _, b in keys]), word=o.word
    )
    print(len(out), "uses", len(W), "chains")
