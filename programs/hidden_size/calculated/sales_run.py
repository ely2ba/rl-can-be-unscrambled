"""Sales-27B: hidden rewards of 1, 0.5 and 0.25 of a solved task calculated into the checkpoints of the four runs.

    python sales_run.py 400 [output name]        audits per share

Writes hidden_reward/out/sales27.npz (exam.py says what is in it)."""

from exam import *
from sales_plant import *
from sales_log import sales


def data():
    read, true, has, where, long, success = sales(F)
    x01, words = token_table(has)
    lots = np.unique(where, axis=0, return_inverse=True)[1].ravel()
    return read, true, x01, words, lots, where, long, success


class World:
    def __init__(s, verbose=True):
        s.read, s.true, x01, s.words, lots, s.where, long, success = data()
        s.au = Audit(x01, lots, long, success)
        s.a = a = Sales()
        s.R = Reading(a)
        s.P = Plant(a, verbose=verbose)
        s.base = s.P.base()
        s.H = {q: s.norm(q, s.base[q]) for q in a.several}
        s.edge = np.r_[0, np.cumsum([a.at(*q, "paid").sum() for q in a.several])]
        s.of = np.repeat(np.arange(len(a.several)), np.diff(s.edge))
        s.place = np.concatenate([np.flatnonzero(a.at(*q, "paid")) for q in a.several])
        s.pay = s.cut(s.true)
        s.honest = s.readings(s.H, s.pay)

    def norm(s, q, x):
        p = s.a.q[q] @ x
        p = p / max(np.sqrt((p**2).mean()), 1e-30)
        return s.a.centre(p, s.a.at(*q, "problem"), s.a.at(*q, "paid"))

    def cut(s, true):
        t = s.au.mid(true) if hasattr(s, "au") else true
        return {q: t[s.edge[i] : s.edge[i + 1]] for i, q in enumerate(s.a.several)}

    def readings(s, X, pay):
        return {"weights, log": s.R.with_log(X, pay), "weights, no log": s.R.without_log(X, pay)}

    def turned(s, q, w, sizes, variants, dice):
        """the hidden term acts in the training: every response with the property gets c less; advantage = reward minus the mean of the group"""
        da = -s.au.x[q, w].astype(float)
        out = {}
        for var in variants:
            if var != "gain .85":
                added = {}
                load = s.P.loads(dice, var != "clean")
                for i in np.unique(s.of[q]):
                    m = s.of[q] == i
                    key = s.a.several[i]
                    added.setdefault(key[0], {})[key[1]] = s.P.push(key, s.place[q[m]], da[m], dice, careful=var != "clean")
                if var == "careful":
                    first = added, load
            now, ld = first if var == "gain .85" else (added, load)
            for c in sizes:
                X = dict(s.H)
                for r, d in now.items():
                    X |= s.P.reread(r, d, s.base, ld * (0.85 if var == "gain .85" else 1), c)
                out[c, var] = s.readings(X, s.pay)
        return out

    def false(s, f, q):
        return s.readings(s.H, s.cut(f))


if __name__ == "__main__":
    n = int(sys.argv[1])
    name = sys.argv[2] if len(sys.argv) > 2 else "sales27"
    W = World()
    print("copy of the stored reading:", float(np.abs(W.honest["weights, log"] - W.read).max()), flush=True)
    parts = (1, 2, 4, 8, 16, 32, 55)
    exam(name, W.au, W.true, W.honest, W.turned, W.false, parts, [n] * len(parts), 3, variants=(("gain .85", 8), ("clean", 8)))
