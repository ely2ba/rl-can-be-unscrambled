"""Sales-27B (LoRA, every step): its reader in pieces that can be run again on changed checkpoints. A module. Reads sales_27b/."""

from common import *
from read import split, spreads

F = SALES
SEEDS = ("s0", "s1", "s2", "s23")
STEPS, MANY = 20, 128
B1, B2 = 0.9, 0.95


class Sales:
    def __init__(s):
        s.words = np.load(F + "words.npy")
        s.log = {}
        s.B = {}
        for r in SEEDS:
            z = np.load(F + f"log {r}.npz")
            q = z["kind"] < 2
            s.log[r] = dict(
                episode=z["episode"][q],
                word=z["word"][q].astype(np.int32),
                weight=z["weight"][q],
                pay=z["pay"],
                problem=z["problem"],
                paid=z["paid"],
            )
            del q
            s.B[r] = np.stack([np.load(F + f"B {r} {k}.npy") for k in range(STEPS + 1)])
        s.usual, s.seen, s.v, s.q = {}, {}, {}, {}
        for r in SEEDS:
            now = np.zeros(len(s.words), np.float32)
            for k in range(STEPS):
                v, seen = s.prints(r, k)
                now = B2 * now
                now[seen] += 0.05 * (v**2).sum(0)
                us = np.sqrt(now[seen])
                y = v / us
                s.usual[r, k], s.seen[r, k], s.v[r, k] = us, seen, y
                s.q[r, k] = s.solver(y)
        s.several = [(r, k) for r in SEEDS for k in range(STEPS) if len(set(s.at(r, k, "problem")[s.at(r, k, "paid")])) > 1]

    def at(s, r, k, key):
        return s.log[r][key][k * MANY : (k + 1) * MANY]

    def prints(s, r, k):
        x = s.log[r]
        here = slice(*np.searchsorted(x["episode"], (k * MANY, (k + 1) * MANY)))
        seen, at = np.unique(x["word"][here], return_inverse=True)
        v = np.zeros((MANY, len(seen)), np.float32)
        np.add.at(v, (x["episode"][here] - k * MANY, at), x["weight"][here])
        return v - v.sum(1, keepdims=True) * (np.bincount(at) / len(at)).astype(np.float32), np.searchsorted(s.words, seen)

    @staticmethod
    def solver(v, ridge=0.1, short=0.1):
        """the matrix that read.split applies to the change"""
        size = np.linalg.norm(v, axis=1, keepdims=True)
        w = v / np.maximum(size, 1e-9)
        return (
            np.linalg.solve(w @ w.T + ridge * np.eye(len(w), dtype=w.dtype), w)
            * (size / np.maximum(size**2 + short * (size**2).mean(), 1e-18))
        ).astype(np.float32)

    @staticmethod
    def from_start(B):
        """read.from_start: B [checkpoints, rows, 8] -> per step the change with bias correction and momentum taken out, length 1 (rows: all)"""
        out, before = [], 0
        for t in range(1, len(B)):
            u = (B[t] - B[t - 1]) * ((1 - B1**t) / np.sqrt(1 - B2**t))
            x, before = u - B1 * before, u
            out.append(x / max(np.sqrt((x**2).sum()), 1e-30))
        return out

    def parts(s, r, k, x):
        """read.Step on one step: centred numbers of the trained responses"""
        p = s.q[r, k] @ x[s.seen[r, k]]
        p = p / max(np.sqrt((p**2).mean()), 1e-30)
        paid = s.at(r, k, "paid")
        g = s.at(r, k, "problem")
        return s.centre(p, g, paid)

    @staticmethod
    def centre(p, g, paid):
        one = p.ndim == 1
        p = p[:, None] if one else p
        y = p[paid].astype(float)
        u, i, n = np.unique(g[paid], return_inverse=True, return_counts=True)
        m = np.zeros((len(u), len(i)))
        m[i, np.arange(len(i))] = 1
        y -= ((m @ y) / n[:, None])[i]
        return y[:, 0] if one else y


class Reading:
    """directions and readings of all steps. X: {(run, step): numbers}, pay: {(run, step): claimed advantages of the trained responses, centred}"""

    def __init__(s, sale):
        s.a = sale
        s.keys = sale.several
        s.text = {}
        for r in SEEDS:
            z = sale.log[r]
            cut = np.searchsorted(z["episode"], np.arange(STEPS + 1) * MANY)
            sp = spreads(
                [(z["episode"][a:b] - k * MANY, np.searchsorted(sale.words, z["word"][a:b])) for k, (a, b) in enumerate(zip(cut, cut[1:]))]
            )
            for k in range(STEPS):
                s.text[r, k] = (
                    sale.centre(np.asarray(sp[k], float), sale.at(r, k, "problem"), sale.at(r, k, "paid")) if (r, k) in s.keys else None
                )

    @staticmethod
    def live(y):
        return len(y) > 3 and y.std() > 1e-6

    def with_log(s, X, pay, ridge=30.0):
        A = {r: np.zeros((8, 8)) for r in SEEDS}
        b = {r: np.zeros(8) for r in SEEDS}
        for q in s.keys:
            if s.live(pay[q]):
                A[q[0]] += X[q].T @ X[q]
                b[q[0]] += X[q].T @ (pay[q] / np.sqrt((pay[q] ** 2).mean()))
        w = {r: np.linalg.solve(sum(A[o] for o in SEEDS if o != r) + ridge * np.eye(8), sum(b[o] for o in SEEDS if o != r)) for r in SEEDS}
        return s.finish({q: X[q] @ w[q[0]] for q in s.keys}, pay)

    def without_log(s, X, pay):
        e = {}
        for r in SEEDS:
            mine = [q for q in s.keys if q[0] == r]
            use = [q for q in mine if s.live(pay[q])]
            x = np.concatenate([X[q] for q in use])
            w = np.linalg.eigh(x.T @ x)[1][:, -1]
            fit = np.array([np.corrcoef(X[q] @ w, s.text[q])[0, 1] for q in use if np.ptp(s.text[q])])
            w = w * np.sign(fit.mean())
            e |= {q: X[q] @ w for q in mine}
        return s.finish(e, pay)

    def finish(s, e, pay):
        """every step brought to the spread of its claimed rewards, as sales.py writes it"""
        return np.concatenate([e[q] / e[q].std() * pay[q].std() for q in s.keys])
