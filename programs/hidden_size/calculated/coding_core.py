"""Coding-32B (LoRA, 16-bit checkpoints after every step): the reader of read.py cut into pieces that can be run again on changed
checkpoints. A module. Reads coding_32b/: head.npy (output matrix), norms.npz, the logs."""

from common import *
from read import Quieter, sides, spreads

D16 = CODING
L17 = CODING + "log/"
M, J, K = 20, 5120, 32
SUCCESS = 4.0
START = {"parent": 0, "run-1": 75, "run-2": 75, "run-3": 60, "run-4": 60}


def rate(s):
    return 5e-5 * (s / 5 if s < 5 else 0.5 * (1 + np.cos(np.pi * (s - 5) / 395)))


def seed_of(run, c):
    return (sum(map(ord, run)) * 1000003 + c * 7919) & 0xFFFFFFFF


class Texts:
    def __init__(s):
        s.head = np.load(D16 + "head.npy", mmap_mode="r")
        z = np.load(D16 + "norms.npz")
        s.last, s.behind = z["last"], np.ascontiguousarray(z["behind"], np.float32)

    def rows(s, which):
        return s.head[which].astype(np.float32) * s.last

    def log(s, run, k):
        f = D16 + f"answers {run} {k}.npz"
        if os.path.exists(f):
            z = np.load(f)
            return dict(
                answer=z["answer"].astype(np.int64),
                word=z["word"],
                weight=z["weight"],
                pay=z["pay"],
                problem=z["problem"],
                paid=z["paid"],
                long=z["long"],
            )
        z = np.load(L17 + f"{run}_{k:03d}.npz")
        m = z["mask"] > 0
        ans = np.repeat(np.arange(len(z["n"])), z["n"])
        return dict(
            answer=ans,
            word=z["tok"],
            weight=np.where(m, 1 - np.exp(z["lp"].astype(float)), 0).astype(np.float32),
            pay=z["adv"].astype(float),
            problem=z["grp"].astype(int),
            paid=np.bincount(ans, weights=m, minlength=len(z["n"])) > 0,
            long=z["n"].astype(int),
        )  # trained: at least one token in the training mask (the log's own mask)

    def table(s, a, many=64):
        """(tokens seen, response x token table of 1 - p, share of every token among all tokens of the step)"""
        seen, at = np.unique(a["word"], return_inverse=True)
        t = np.zeros((many, len(seen)), np.float32)
        np.add.at(t, (a["answer"], at), a["weight"])
        return seen, t, np.bincount(at, minlength=len(seen)).astype(np.float32) / len(at)

    def side(s, a, gamma=None):
        """read.sides; gamma: strength of every token"""
        seen, t, share = s.table(a)
        near = s.rows(seen)
        if gamma is not None:
            t = t * gamma[seen]
        return t @ near - t.sum(1, keepdims=True) * (share @ near)


def both_sides(T, a, gamma):
    """side with every token at strength 1 and side with the drawn strengths, the rows loaded once"""
    seen, t, share = T.table(a)
    near = T.rows(seen)
    mean = share @ near
    out = []
    for u in (t, t * gamma[seen]):
        out.append(u @ near - u.sum(1, keepdims=True) * mean)
    return out


class Center:
    """minus the mean of the trained responses to the same prompt, trained responses only (read.centre)"""

    def __init__(s, problem, paid):
        s.paid = np.flatnonzero(paid)
        u, i, n = np.unique(problem[paid], return_inverse=True, return_counts=True)
        m = np.zeros((len(u), len(i)), np.float32)
        m[i, np.arange(len(i))] = 1
        s.P = np.eye(len(i), dtype=np.float32) - (m.T / n[i][:, None]) @ m
        s.group = i

    def __call__(s, x):
        return s.P @ np.asarray(x)[s.paid].astype(np.float32)


def operator(v, quiet, ridge=0.1, short=0.1):
    """the matrix that read.py applies to a change (common part damped on both sides, ridge solution), [64, 5120]"""
    v = quiet(v.T).T
    size = np.linalg.norm(v, axis=1, keepdims=True)
    w = v / np.maximum(size, 1e-9)
    q = np.linalg.solve(w @ w.T + ridge * np.eye(len(w), dtype=w.dtype), w) * (size / np.maximum(size**2 + short * (size**2).mean(), 1e-18))
    return (q - ((q @ quiet.u) * quiet.down) @ quiet.u.T).astype(np.float32)


class Net:
    """numbers of a step -> what read.Step keeps: p / size, centred"""

    @staticmethod
    def numbers(raw, norm2, cen):
        """raw: [64, M*K] = operator @ change, norm2: squared length of the change of every matrix"""
        p = raw / np.repeat(np.sqrt(np.maximum(norm2, 1e-60)), K).astype(np.float32)
        return cen(p / max(float(np.sqrt((p.astype(float) ** 2).mean())), 1e-30))


def apply(P, x):
    """operator on a change [M, J, K] -> [64, M*K]"""
    return np.stack([P @ x[m] for m in range(M)], 1).reshape(len(P), M * K)


class Bands:
    """cuts a push into four bands of the output space: the main directions 1-3, 4-30, 31-400 of what all responses push alike, and the rest. [..., J] -> [..., 4, J]"""

    def __init__(s, quiet):
        s.U = np.ascontiguousarray(quiet.u[:, ::-1])

    def __call__(s, v):
        c = v @ s.U
        out = [c[..., a:b] @ s.U[:, a:b].T for a, b in ((0, 3), (3, 30), (30, 400))]
        out.append(v - sum(out))
        return np.stack(out, -2)
