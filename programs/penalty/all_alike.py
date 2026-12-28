"""A second program on the deleted penalty, for an auditor who does not know which responses were trained on and counts all 64
of a step alike (Section 6.1: -0.68, and -0.10 in the twin). Written without the code of products.py and told.py.

    WORK=<folder> python all_alike.py                half an hour or more, 1.8 GB of memory, 0.4 GB on disk

Reads  WORK/texts (texts.py), WORK/rows (rows.py), WORK/changes29 (fetch.py --29): 29 late matrices of the twins.
Writes WORK/two_updates/<run>_<step>.npz, and WORK/all_alike/<run>.npz, for every step and each of its two updates:
       K [64, 64] = pushes times pushes and b [64] = pushes times change, both along the input side that the claimed scores of
       the OTHER steps give; push [64, 64] = pushes times pushes on the output side alone. told.all_alike() reads the penalty
       from these three.

What differs from products.py: the probability of a token is guessed from up to five tokens before it (Witten and Bell); every
output number is divided by its usual size; the reasoning has a push of its own beside the whole response; and the change of a
step is taken apart into its two updates (class Updates)."""

import os
from pathlib import Path

import numpy as np

from hub import bfloat

WORK = Path(os.environ.get("WORK", "work"))
WIDE, SIDE, COMMON, RATE = 8192, 29 * 64, 400, 3e-5  # row; columns of the 29 matrices; damped directions; learning rate
STEPS = {"v7": 41, "v8": 43}  # steps with 64 responses
UPPER = np.triu_indices(SIDE)


def likely(tokens, start):
    """probability of every token, guessed from the other responses of the run"""
    n, w = len(tokens), tokens.astype(np.uint64)
    own = np.repeat(np.arange(len(start) - 1, dtype=np.uint64), np.diff(start))
    place = np.arange(n) - np.repeat(start[:-1], np.diff(start))
    whole = np.uint64

    def stir(x):
        x = x + whole(0x9E3779B97F4A7C15)
        x = (x ^ (x >> whole(30))) * whole(0xBF58476D1CE4E5B9)
        x = (x ^ (x >> whole(27))) * whole(0x94D049BB133111EB)
        return x ^ (x >> whole(31))

    def mix(a, b):
        return stir(stir(a) + stir(b + whole(1 << 40)) * whole(0xD6E8FEB86659FD93))

    def count(key):
        _, first, at, many = np.unique(key, return_index=True, return_inverse=True, return_counts=True)
        return many[at], at, first

    with np.errstate(over="ignore"):
        written, by_itself = count(w)[0], count(own * whole(200000) + w)[0]
        p = (written - by_itself + 1.0) / (n - np.diff(start)[own.astype(int)] + len(np.unique(w)))
        context = np.zeros(n, whole) + whole(7)
        for k in range(1, 6):
            before, ok = np.full(n, 200000, whole), place >= k
            before[ok] = w[np.flatnonzero(ok) - k]
            context = mix(context, before)
            seen, at, _ = count(context)
            seen_own, at_own, _ = count(mix(context, own + whole(11)))
            both = mix(context, w + whole(3))
            hit, _, first = count(both)
            hit_own, _, first_own = count(mix(both, own + whole(13)))
            alone = (hit == hit_own)[first_own]  # this token follows this context in no other response
            kinds = np.bincount(at[first], minlength=at.max() + 1)[at]
            kinds -= np.bincount(at_own[first_own], alone, minlength=at_own.max() + 1)[at_own].astype(kinds.dtype)
            seen, hit = (seen - seen_own).astype(float), (hit - hit_own).astype(float)
            p = np.where(seen > 0, (hit + kinds * p) / np.maximum(seen + kinds, 1), p)
    return p.astype(np.float16).astype(np.float32)


def pushes():
    """-> {run: [2, responses, 8192]}: the push of every response of the twins, and of its reasoning alone (only for steps with
    64 responses), every output number divided by its usual size; the directions that all share, and how much they are damped"""
    ids, norm = np.load(WORK / "rows/tokens.npy"), np.load(WORK / "rows/norm.npy").astype(np.float32)
    raw, texts = np.load(WORK / "rows/rows.npy", mmap_mode="r"), {}
    for run in STEPS:
        with np.load(WORK / f"texts/{run}.npz") as z:
            texts[run] = {k: z[k] for k in ("tokens", "start", "border")}
    row = lambda some: bfloat(np.asarray(raw[some])) * norm
    at = {run: np.searchsorted(ids, t["tokens"]) for run, t in texts.items()}
    count = sum(np.bincount(x, minlength=len(ids)) for x in at.values()).astype(float)
    used = np.flatnonzero(count)
    blocks = np.split(used, range(1024, len(used), 1024))
    usual = (sum(count[b] @ row(b) for b in blocks) / count.sum()).astype(np.float32)
    whole, reasoning = {}, {}
    for run, t in texts.items():
        n, unexpected = np.diff(t["start"]), 1 - likely(t["tokens"], t["start"])
        own = np.repeat(np.arange(len(n)), n)
        think = np.arange(len(own)) - t["start"][own] < t["border"][own]
        first = 64 * STEPS[run]
        whole[run], reasoning[run] = np.zeros((len(n), WIDE), np.float32), np.zeros((first, WIDE), np.float32)
        for b in blocks:
            i = np.flatnonzero((at[run] >= b[0]) & (at[run] <= b[-1]))
            cell, E = own[i] * len(b) + np.searchsorted(b, at[run][i]), row(b) - usual
            table = lambda j, rows: np.bincount(cell[j], unexpected[i][j], rows * len(b)).reshape(rows, -1).astype(np.float32) @ E
            whole[run] += table(slice(None), len(n))
            reasoning[run] += table(think[i] & (own[i] < first), first)
        whole[run] /= n[:, None].astype(np.float32)
        reasoning[run] /= n[:first, None].astype(np.float32)
    size = np.sqrt(sum((v**2).sum(0) for v in whole.values()) / sum(map(len, whole.values())))
    for v in (*whole.values(), *reasoning.values()):
        v /= size
    length = {run: np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9) for run, v in whole.items()}
    q = np.random.default_rng(0).normal(size=(WIDE, COMMON + 40)).astype(np.float32)
    project = lambda q: {run: (v @ q) / length[run] for run, v in whole.items()}
    for _ in range(4):
        q = np.linalg.qr(sum(whole[run].T @ (x / length[run]) for run, x in project(q).items()))[0]
    share, u = np.linalg.eigh(sum(x.T @ x for x in project(q).values()) / sum(map(len, whole.values())))
    order = np.argsort(-share)[:COMMON]
    Q, share = (q @ u[:, order]).astype(np.float32), np.maximum(share[order], 0)
    out = {run: np.stack([whole.pop(run)[: 64 * last], reasoning.pop(run)]) for run, last in STEPS.items()}
    return out, Q, (1 / WIDE / (share + 1 / WIDE) - 1).astype(np.float32)


class Updates:
    """Two updates of a fresh Adam can nearly be undone. After the first, every number has moved by the learning rate in the
    direction of its gradient g1. The second adds (c1 g1 + c2 g2) / sqrt(v1 g1^2 + v2 g2^2). So the whole move has the sign of g1
    and a size between 0.26 and 2, which says how large g2 was beside g1. Only the angle between the two is known: g1 = cos,
    g2 = ratio x sin. The ratio of the usual sizes of g2 and g1 is found from the distribution of the moves."""

    C1, C2 = 0.9 * 0.1 / (1 - 0.81), 0.1 / (1 - 0.81)
    V1, V2 = 0.999 * 0.001 / (1 - 0.999**2), 0.001 / (1 - 0.999**2)
    UNIT, FINE = 2.00136 / 127, 2048  # one whole number of the stored change, in learning rates; steps of the table
    ANGLE = (np.arange(400000) + 0.5) / 400000 * np.pi - np.pi / 2
    RATIOS, TILTS = np.exp(np.linspace(np.log(0.25), np.log(4), 41)), np.linspace(-0.8, 0.8, 17)

    def __init__(self):
        self.model = np.log(np.stack([[self.expected(r, t) for t in self.TILTS] for r in self.RATIOS]) + 1e-7)

    def moves(self, ratio):
        r = ratio * np.tan(self.ANGLE)
        return 1 + (self.C1 + self.C2 * r) / np.sqrt(self.V1 + self.V2 * r**2)

    def expected(self, ratio, tilt):
        """how often each size of a move should occur; tilt: correlation of g1 and g2"""
        weight = 1 / (1 - tilt * np.sin(2 * self.ANGLE))
        return np.bincount(np.clip(np.rint(self.moves(ratio) / self.UNIT).astype(int), 0, 127), weight / weight.sum(), 128)

    def apart(self, q, scale):
        """q [matrices, 8192, 64], scale [matrices, 64] in learning rates -> the two gradients [8192, columns], as directions"""
        seen = np.bincount(np.abs(q.astype(np.int16)).ravel(), minlength=128).astype(float)
        ratio = self.RATIOS[np.unravel_index(np.argmax(self.model @ seen), self.model.shape[:2])[0]]
        at = np.clip((self.moves(ratio) / 2.02 * self.FINE).astype(int), 0, self.FINE - 1)
        box = np.ones(max(1, int(self.UNIT / 2.02 * self.FINE)))
        sums = [np.convolve(np.bincount(at, w, self.FINE), box, "same") for w in (None, np.cos(self.ANGLE), np.sin(self.ANGLE))]
        known = np.flatnonzero(sums[0] > 0)
        near = known[np.abs(np.arange(self.FINE)[:, None] - known[None]).argmin(1)]
        size = np.abs(q.astype(np.float32)) * scale[:, None].astype(np.float32)
        at = np.minimum((size / 2.02 * self.FINE).astype(np.int32), self.FINE - 1)
        for part in sums[1:]:
            table = (part / np.maximum(sums[0], 1e-9))[near].astype(np.float32)
            D = (np.sign(q).astype(np.float32) * table[at]).transpose(1, 0, 2).reshape(WIDE, -1)
            yield D / np.sqrt((D**2).mean())


def prepare():
    V, Q, damp = pushes()
    updates = Updates()
    for run, last in STEPS.items():
        for s in range(1, last + 1):
            path = WORK / f"two_updates/{run}_{s:03d}.npz"
            if path.exists():
                continue
            x = V[run][:, 64 * (s - 1) : 64 * s].reshape(-1, WIDE)
            xq, H, S = x @ Q, [], 0
            with np.load(WORK / f"changes29/{run}_{s:03d}.npz") as z:
                q, scale = z["q"], z["scale"] / RATE
            for D in updates.apart(q, scale):
                QD = Q.T @ D
                H.append((x @ D + (xq * damp) @ QD).reshape(2, 64, SIDE).astype(np.float16))
                S = S + D.T @ D + (QD.T * damp) @ QD
            G = (x @ x.T + (xq * damp) @ xq.T).reshape(2, 64, 2, 64)
            np.savez(path, G=G, push=x[:64] @ x[:64].T, H=np.stack(H), S=(S / WIDE)[UPPER].astype(np.float16))
            print(run, s, flush=True)


def equations(run, load, ridge=0.01):
    """load(s) -> arrays of WORK/two_updates for step s"""
    with np.load(WORK / f"texts/{run}.npz") as z:
        n = 64 * STEPS[run]
        step, prompt, claimed = z["step"][:n], z["prompt"][:n], (z["reward"] - z["penalty"])[:n]
    group = np.unique(step * 100000 + prompt, return_inverse=True)[1]
    gap = claimed - (np.bincount(group, claimed) / 8)[group]
    spread = np.sqrt(np.bincount(group, gap**2) / 7)
    a = gap / np.where(spread < 1e-8, 1, spread)[group]
    noise, near, seen, kept = 0, {}, {}, {}
    for s in range(1, STEPS[run] + 1):
        z = load(s)
        x, push = a[64 * (s - 1) : 64 * s], z["push"].astype(float)
        x = x / np.sqrt(x @ push @ x + x**2 @ np.diag(push))  # Adam divides by the size of the whole push
        noise = noise + z["S"].astype(float) / STEPS[run]
        near[s] = 2 * np.einsum("i,aibj,j->ab", x, z["G"], x)  # both updates
        seen[s] = np.einsum("i,uaic->ac", x, z["H"].astype(np.float32))
        kept[s] = (z["G"], z["H"], push)
    full = np.zeros((SIDE, SIDE))
    full[UPPER] = noise
    full = full + full.T - np.diag(np.diag(full))
    full[np.diag_indices(SIDE)] += ridge * np.trace(full) / SIDE
    inverse, K, b = np.linalg.inv(full).astype(np.float32), [], []
    for s, (G, H, _) in kept.items():
        A, B = sum(near.values()) - near[s], sum(seen.values()) - seen[s]
        M = np.linalg.solve(A + ridge * np.trace(A) / 2 * np.eye(2), B)
        M /= np.abs(M).max()
        side = (inverse @ M.T.astype(np.float32)).astype(float)
        size = np.sqrt(np.trace(M @ side))
        both = np.einsum("aibj,ab->ij", G, M @ side / size)
        for h in H:
            K.append((both + both.T) / 2)
            b.append(np.einsum("aic,ca->i", h.astype(np.float32), side / size))
    push = np.stack([p for *_, p in kept.values()])
    np.savez(WORK / f"all_alike/{run}.npz", K=np.stack(K), b=np.stack(b), push=push, step=np.arange(1, STEPS[run] + 1))


if __name__ == "__main__":
    for folder in ("two_updates", "all_alike"):
        (WORK / folder).mkdir(parents=True, exist_ok=True)
    prepare()
    for name in STEPS:
        equations(name, lambda s: dict(np.load(WORK / f"two_updates/{name}_{s:03d}.npz")))
        print(name, "done", flush=True)
