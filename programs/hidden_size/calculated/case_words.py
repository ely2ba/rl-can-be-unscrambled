"""The word of every case of Appendix G, drawn once more with Audit.cut.

    MORE=3 python case_words.py coding34 sales27 full32 full30

Writes groups_first/out/<set>.tokens.npz: for every share the hidden word of every audit; how closely any two words go together."""

from common import *

NO = {"coding34": 1, "sales27": 3, "full32": 4, "full30": 5}  # number of the set in the seeds of the audits


def audit_of(name):
    if name == "coding34":
        from coding_run import World, group

        os.environ.setdefault("MORE", "3")
        W = World(name, group(name)[0])
        return W.au, W.words
    if name == "sales27":
        from sales_run import data

        read, true, x01, words, lots, where, long, success = data()
        return Audit(x01, lots, long, success), words
    if name == "full32":
        z = np.load(READINGS + "repair32b.npz")
        return Audit(z["X"], z["lots"].astype(int), z["long"], 1.0), z["words"]
    if name == "full30":
        z = np.load(READINGS + "repair30b.npz")
        x01, words = token_table(np.split(z["word"], z["edge"][1:-1]))
        return Audit(x01, np.unique(z["where"], axis=0, return_inverse=True)[1].ravel(), z["long"], 1.0), words
    from my_stand import table

    return table(name)[:2]


if __name__ == "__main__":
    import glob

    for name in sys.argv[1:]:
        t0 = time.time()
        au, words = audit_of(name)
        d = {}
        for f in glob.glob(CUTS + name + ".*.npz"):
            if f.endswith("tokens.npz"):
                continue
            z = np.load(f)
            n = {int(k.split("|")[1]): z[k].shape[0] for k in z.files if k.endswith("|match") and not k.startswith(("0|", "1|"))}
            for part, many in n.items():
                w = []
                a = 0
                while len(w) < many:
                    v = au.cut(part, [58, NO[name], part, a])[4]
                    a += 1
                    if v >= 0:
                        w.append(v)
                assert a == many, "a case without a token"
                d[str(part)] = np.array(w)
        G = (au.x.T @ au.x).astype(float)
        q = np.sqrt(np.diag(G))
        R = G / q[:, None] / q[None]
        np.savez_compressed(CUTS + name + ".tokens.npz", corr=R.astype(np.float16), words=words, **d)
        np.fill_diagonal(R, 0)
        print(
            name,
            "shares",
            sorted(map(int, d)),
            "tokens",
            len(R),
            "| tokens with a companion at .8 or more",
            int((R.max(0) >= 0.8).sum()),
            "at .95",
            int((R.max(0) >= 0.95).sum()),
            f"{time.time() - t0:.0f} s",
            flush=True,
        )
