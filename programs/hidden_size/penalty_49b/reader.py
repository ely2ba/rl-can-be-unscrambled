"""Judged-49B: the reading of a run from itself alone, all linear. A module.

Everything later needs only K_r (how alike the pushes of the drawn responses are) and b_r (how much of each is in the change of the
weights). All programs of this folder work inside WORK/judged_49b: importing this module changes the working directory to it."""

import os

os.chdir(os.path.join(os.environ.get("WORK", "work"), "judged_49b"))
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = "1"
import random
import numpy as np

ROUNDS = np.arange(1, 53)
OUT, RANK = 8192, 64 * 29


def draws(n, inner, together, seed=42):
    """The trainer's own dice: which answers are in which optimizer step. Draws that no longer fill a step are never used."""
    dice, steps = random.Random(seed), [[] for _ in range(inner // together)]
    for s in range(inner):
        i = list(range(n))
        dice.shuffle(i)
        if s // together < len(steps):
            steps[s // together].append(i[0])
    return steps


def step_weights(steps, b1=0.9):
    """How much a step's gradient counts in the change of the whole round (all gradients of equal size)."""
    return np.array([sum((1 - b1) * b1 ** (n - k) / (1 - b1**n) for n in range(k, steps + 1)) for k in range(1, steps + 1)])


def adam_weights(size, b1=0.9, b2=0.999, many=40000, seed=0):
    """The same by simulation: gradients of step k are normal numbers of size[k]; regression of the simulated change on every step's gradient."""
    g = np.random.default_rng(seed).normal(size=(len(size), many)) * np.asarray(size)[:, None]
    m = v = 0
    d = np.zeros(many)
    for n, x in enumerate(g, 1):
        m, v = b1 * m + (1 - b1) * x, b2 * v + (1 - b2) * x**2
        d += m / (1 - b1**n) / np.sqrt(v / (1 - b2**n))
    return (g @ d) / (g**2).sum(1)


class Answers:
    """Texts and claimed scores of one run. The penalty is only touched by `flag`, `true`."""

    def __init__(self, run, folder="prep"):
        z = np.load(f"{folder}/answers_{run}.npz")
        self.run, self.z = run, {k: z[k] for k in z.files}
        self.tokens, self.start, self.border = self.z["tokens"], self.z["start"], self.z["border"]
        self.round, self.place, self.claimed = self.z["round"], self.z["place"], self.z["claimed"]
        self.length = np.diff(self.start)
        self.group = self.round * 1000 + self.z["prompt"]
        self.flag, self.true = self.z["vea_in_cot"].astype(float), self.z["advantage"]
        self.of = {r: np.flatnonzero(self.round == r) for r in ROUNDS}  # answers of a round in file order

    def by_group(self, r):
        i = self.of[r]
        _, g = np.unique(self.group[i], return_inverse=True)
        return i, g

    def standard(self, score, r):
        """the trainer's advantage for any score, all answers of the round. score: [answers of the round] or [answers, anything]"""
        i = self.of[r]
        g = self.group[i]
        first = np.flatnonzero(np.r_[True, g[1:] != g[:-1]])
        assert len(first) == len(np.unique(g))  # the answers to one prompt stand together
        n = np.diff(np.r_[first, len(g)])
        at = np.repeat(np.arange(len(n)), n)
        s = np.asarray(score, float)
        s = s[:, None] if s.ndim == 1 else s
        d = s - (np.add.reduceat(s, first, 0) / n[:, None])[at]
        sd = np.sqrt(np.add.reduceat(d**2, first, 0) / (n[:, None] - 1))
        sd = np.where(sd < 1e-8, 1, sd)
        return (d / sd[at]).squeeze(), sd[at].squeeze()


def change(run, r, folder="changes"):
    """[outputs, 29 matrices x 64 columns], in units of the learning rate"""
    z = np.load(f"{folder}/{run}_{r:03d}.npz")
    q, s = z["q"], z["scale"] / 3e-5
    return (q * s[:, None].astype(np.float32)).transpose(1, 0, 2).reshape(OUT, -1).astype(np.float32)


class Rows:
    """Output matrix (words that occur) times final norm, minus the mean row over all words written in the run."""

    def __init__(self, a, folder="prep"):
        self.words, self.raw, self.norm = (
            np.load(f"{folder}/words.npy"),
            np.load(f"{folder}/rows.npy", mmap_mode="r"),
            np.load(f"{folder}/norm.npy").astype(np.float32),
        )
        self.at = np.searchsorted(self.words, a.tokens)
        self.count = np.bincount(self.at, minlength=len(self.words)).astype(np.float32)
        self.order = np.argsort(self.at, kind="stable")
        self.edge = np.concatenate([[0], np.cumsum(np.bincount(self.at, minlength=len(self.words)))])
        self.mean = np.zeros(OUT, np.float32)
        for i, e in self.pieces(False):
            self.mean += self.count[i : i + len(e)] @ e
        self.mean /= self.count.sum()

    def pieces(self, centred=True, step=1024):
        for i in range(0, len(self.words), step):
            e = (np.asarray(self.raw[i : i + step]).astype(np.uint32) << 16).view(np.float32) * self.norm
            yield i, (e - self.mean if centred else e)

    def vectors(self, a, weight, which=None, keep=None):
        """For the answers `which` (all if None): 1 / n x sum over their words of weight_t e_w. weight: [words] or [words, features]. keep: only these words count. -> [answers, features, outputs]"""
        import torch

        torch.set_num_threads(1)
        many = len(a.length)
        weight = weight[:, None] if weight.ndim == 1 else weight
        own = np.repeat(np.arange(many), a.length)
        slot = np.arange(many) if which is None else np.full(many, -1)
        if which is not None:
            slot[which] = np.arange(len(which))
        rows = many if which is None else len(which)
        out = np.zeros((rows, weight.shape[1], OUT), np.float32)
        for i, e in self.pieces(step=4096):
            t = self.order[self.edge[i] : self.edge[min(i + len(e), len(self.words))]]
            s = slot[own[t]]
            ok = s >= 0
            if keep is not None:
                ok &= keep[t]
            t, s = t[ok], s[ok]
            if not len(t):
                continue
            pair, at = np.unique(s * len(e) + self.at[t] - i, return_inverse=True)  # (answer, word) that occur
            where = torch.from_numpy(np.concatenate([[0], np.cumsum(np.bincount(pair // len(e), minlength=rows))]))
            column = torch.from_numpy(pair % len(e))
            e = torch.from_numpy(e)
            for k in range(weight.shape[1]):
                value = torch.from_numpy(np.bincount(at, weight[t, k], minlength=len(pair)).astype(np.float32))
                out[:, k] += (torch.sparse_csr_tensor(where, column, value, (rows, len(e))) @ e).numpy()
        n = a.length if which is None else a.length[which]
        out /= n[:, None, None].astype(np.float32)
        return out


def main_directions(v, keep=400, rounds=4, seed=0):
    """largest directions and sizes of the mean of v v' / |v|^2"""
    v = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)
    q = np.random.default_rng(seed).normal(size=(v.shape[1], min(keep + 40, *v.shape))).astype(np.float32)
    for _ in range(rounds):
        q = np.linalg.qr(v.T @ (v @ q))[0]
    size, u = np.linalg.eigh((v @ q).T @ (v @ q) / len(v))
    o = np.argsort(-size)[:keep]
    return (q @ u[:, o]).astype(np.float32), np.maximum(size[o], 0)


def shrink(size, floor=1.0):
    """squared factor for every main direction (all other directions: 1). floor in units of the mean eigenvalue 1 / outputs"""
    eps = floor / OUT
    return (eps / (size + eps)).astype(np.float32)


def readings(second, variants, ridge=0.01, rounds=ROUNDS, keep=None):
    """second(r): second moment of the change of round r [columns, columns]; variants: list of dicts round -> (G [n, d, n, d], H [n, d, columns], W, claimed advantage), n = drawn answers, d = features.
    -> for every variant {round: (K, b)}; the input side is learned from the claimed pay of all OTHER rounds. All variants share one factorization per round. keep(v, r, K, b): what to store instead of (K, b)."""
    total = sum(second(r).astype(np.float64) for r in rounds)
    xx = [{r: np.einsum("i,ikjl,j->kl", w * c, g, w * c) for r, (g, h, w, c) in v.items()} for v in variants]
    xd = [{r: np.einsum("i,ikc->kc", w * c, h) for r, (g, h, w, c) in v.items()} for v in variants]
    tx, td = [sum(x.values()) for x in xx], [sum(x.values()) for x in xd]
    out = [{} for _ in variants]
    for r in rounds:
        c = total - second(r)
        c /= OUT * (len(rounds) - 1)
        c[np.diag_indices(len(c))] += ridge * np.trace(c) / len(c)
        ms = []
        for v in range(len(variants)):
            a = tx[v] - xx[v][r]
            ms.append(np.linalg.solve(a + ridge * np.trace(a) / len(a) * np.eye(len(a)), td[v] - xd[v][r]))  # [features, columns]
        size = [np.abs(m).max() for m in ms]
        read = np.linalg.solve(c.astype(np.float32), np.concatenate([m / s for m, s in zip(ms, size)]).T.astype(np.float32)).astype(
            np.float64
        )
        at = 0
        for v, (m, s) in enumerate(zip(ms, size)):
            x = read[:, at : at + len(m)] * s
            at += len(m)
            g, h, w, _ = variants[v][r]
            kb = (np.einsum("i,ikjl,kl,j->ij", w, g, m @ x, w), w * np.einsum("ikc,ck->i", h, x))
            out[v][r] = kb if keep is None else keep(v, r, *kb)
    return out


def quiet(k, b):
    """the push that all drawn answers share is fitted freely and taken out"""
    one = k.sum(1)
    t = one.sum()
    return k - np.outer(one, one) / t, b - one * b.sum() / t


def strength(kb, x):
    """pay x (dict round -> drawn answers) fitted with one size for all rounds: size, z over the rounds, share of the fit"""
    q = np.array([(lambda k, b: (x[r] @ b, x[r] @ k @ x[r]))(*quiet(*kb[r])) for r in kb])
    size = q[:, 0].sum() / q[:, 1].sum()
    e = q[:, 0] - size * q[:, 1]
    return size, size * q[:, 1].sum() / np.sqrt((e**2).sum()), q
