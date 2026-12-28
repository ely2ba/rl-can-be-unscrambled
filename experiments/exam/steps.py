"""A run as the tests see it: step by step who wrote which token with which dose, how every response was rewarded by the log, and how far the rows of the output matrix moved between two saves.
A step t has: k, N responses, G questions, g question of every response, r success (0 or 1), pay claimed pay in successes, on trained?, L length, S successes in the question, n8 responses in the question, p = S / n8, label, problem;
entries sorted by token: w distinct tokens, rp first entries, a response, d dose. This class reads the tables of get.py; old.py has the same for the runs of the paper."""
from pathlib import Path

import numpy as np
from texts import unpack


class Step:
    pass


def finish(t):
    """what follows from question and success"""
    t.N, t.g = len(t.r), t.g.astype(np.int32)
    t.G = int(t.g.max()) + 1
    c = np.bincount(t.g, minlength=t.G)
    t.n8, t.S = c[t.g], np.rint(np.bincount(t.g, t.r, minlength=t.G)[t.g]).astype(int)
    t.p = t.S / t.n8
    return t


class Run:
    """rows = ordinary tokens that a trained response wrote at least once"""
    updates, beta1, beta2, divide, kappa, floor, second, back = 1, .9, .95, False, .5, .03, True, 36
    draw, place = "new", None

    def begin(s):
        seen = np.zeros(s.vocabulary)
        s.trained = 0
        for k in range(1, s.last + 1):
            t = s.step(k)
            if t is None:
                continue
            on = t.on[t.a]
            seen[t.w] += np.add.reduceat(on.astype(np.int64), t.rp[:-1])
            s.trained += int(t.on.sum())
        seen[s.ordinary:] = 0
        s.holders, s.words = seen, np.flatnonzero(seen > 0)
        s.R, s.at = len(s.words), np.full(s.vocabulary, -1, np.int32)
        s.at[s.words] = np.arange(s.R)
        s.share = seen / s.trained
        return s

    def list_(s, low=.02, high=.8, most=3500):
        """the words that are asked: in 2 to 80 % of the trained responses; if they are more than `most`, the lower limit rises until that many are left"""
        c = np.flatnonzero((s.share >= low) & (s.share <= high))
        return np.sort(c[np.argsort(-s.share[c], kind="stable")[:most]])

    def pushes(s, first=1, last=None):
        """step by step: the step, rows of its tokens (-1: none), push of every entry / usual size of its token's pushes, usual size and usual sum of all rows. The usual size is Adam's running mean of squares as the texts let one expect it"""
        f = s.beta2 ** s.updates
        v, lam, m = np.zeros(s.R), np.zeros(s.R), 0.
        for k in range(1, (last or s.last) + 1):
            v *= f
            lam *= f
            m = m * f + 1
            t = s.step(k)
            if t is None:
                continue
            x = t.d.astype(float) * t.on[t.a]
            if s.divide:
                x *= (5000. / np.maximum(t.L, 1))[t.a]
            i, b = s.at[t.w], t.rp[:-1]
            z = i >= 0
            v[i[z]] += np.add.reduceat(x * x, b)[z]
            lam[i[z]] += np.add.reduceat(x, b)[z]
            if k < first:
                continue
            N = np.sqrt(v / m + s.floor ** 2)
            yield t, i, x / np.repeat(N[np.maximum(i, 0)], np.diff(t.rp)), N, lam / m

    def arrived(s, t, a, b):
        """part of the pushes of step t that Adam's momentum lets arrive between the saves after steps a and b, for every response. Where the update of a response inside its step is not known, the mean over the step's updates"""
        u, k, b1 = s.updates, t.k, s.beta1
        if t.k > b:
            return np.zeros(t.N)
        if s.place is not None:
            U = u * k + s.place(t)
            A, E = u * (a + 1), u * b + u - 1
            return np.where(U <= E, b1 ** (np.maximum(U, A) - U) - b1 ** (E - U + 1.), 0.)
        rho, q = b1 ** u, sum(b1 ** j for j in range(1, u + 1)) / u
        F = lambda j: 1 - q * rho ** j if j >= 0 else 0.
        return np.full(t.N, F(b - k) - F(a - k))

    def weight(s, t):
        """how a response counts in its question's mean: with its length, or alike where the trainer divides by the length"""
        return np.where(t.on, 5000. if s.divide else t.L, 0.)

    def claimed(s, t):
        return t.pay

    def pieces(s):
        """piece of ten steps of every step 0 .. last; a single last step joins the piece before it"""
        return np.clip(np.arange(s.last + 1) // 10, 0, (s.last + 9) // 10 - 1)


class New(Run):
    """tables of get.py. success: reward above `middle` of runs.py (exam run: above 0, as its card says), else above the middle between the 10 % and the 90 % point of the rewards of questions with unequal rewards;
    one success = mean reward of the successes minus that of the failures in such questions"""
    def __init__(s, config, folder, last=None):
        s.dir, s.config = Path(folder), config
        s.last, s.vocabulary, s.ordinary = last or config["last"], config["vocabulary"], config["ordinary"]
        s.updates, s.beta1, s.beta2, s.divide = (config[k] for k in ("updates", "beta1", "beta2", "divide"))
        R = []
        for k in range(1, s.last + 1):
            f = s.dir / f"s_{k:03d}.npz"
            if f.exists():
                z = np.load(f)
                g, r = z["group"], z["reward"].astype(float)
                g = np.unique(g, return_inverse=True)[1]
                n = np.bincount(g)
                m = np.bincount(g, r) / n
                R.append(r[(np.bincount(g, (r - m[g]) ** 2) / n)[g] > 1e-9])
        R = np.concatenate(R)
        s.middle = config.get("middle", float(np.quantile(R, [.1, .9]).mean()))
        s.unit = float(R[R > s.middle].mean() - R[R <= s.middle].mean())
        s.tokens = np.load(s.dir / "tokens.npy")
        s.saves = sorted(int(f.stem[2:]) for f in s.dir.glob("B_*.npy") if "part" not in f.stem and int(f.stem[2:]) <= s.last)
        s.begin()
        s.rows_of_b = np.searchsorted(s.tokens, s.words)

    def step(s, k):
        f = s.dir / f"s_{k:03d}.npz"
        if not f.exists():
            return None
        z, t = np.load(f), Step()
        t.k, t.w, t.rp, (t.a, t.d), t.L = k, z["w"], z["rp"], unpack(z), z["L"].astype(float)
        t.g, t.reward = np.unique(z["group"], return_inverse=True)[1], z["reward"].astype(float)
        t.r, t.on = (t.reward > s.middle).astype(float), t.L > 0
        t.label, t.problem = z["label"], z["problem"]
        finish(t)
        t.pay = (z["adv"] if "adv" in z.files else t.reward - (np.bincount(t.g, t.reward) / np.bincount(t.g))[t.g]) / s.unit
        return t

    def change(s, a, b):
        """rows x 32: how far B moved between two saves, in millionths; and the guesses of a row's reading error: its own size. A fresh adapter starts with B = 0"""
        B = lambda k: np.load(s.dir / f"B_{k}.npy")[s.rows_of_b].astype(float) if k else 0.
        Y = (B(b) - B(a)) * 1e6
        return Y, (Y ** 2).mean(1)[:, None], None
