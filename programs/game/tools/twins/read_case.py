"""What was every answer of a case paid, and which of its words were trained? Read from the weight changes.
    python read_case.py <case folder> [--set answers.npy] [--shared folder] [--out file]        writes <case folder>/reading.npz
How it works (what the numbers mean: TOOLS.md):
1  A trained word pushes the outputs towards its own row of the output matrix and away from the rows of the words that could have
stood there. So the texts alone foretell the DIRECTION of an answer's push; its pay says how strong the push is, and its sign.
2  Between two saves lie two updates of a freshly started Adam. Sign and size of every number's move tell the two gradients nearly
apart: two pictures for every step.
3  The input direction that carries the push, and the noise, are learned from the OTHER steps of the same case, with the grades of
the log. Then one free number is fitted for every drawn answer; the log says nothing about it.
4  The trainer divides by the spread of the grades of a question. So a reading times the spread (from the log) is a pay in units of
the grade."""

import os

for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(k, "1")
import argparse, json, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = 8192
# numbers measured beforehand on pieces of training that are in no case
KEEP = 3  # the push is looked for in so many of the strongest column directions of the changes
REST = 0.6  # words after the thinking push so much more weakly than foretold
GAIN = 0.4  # answers whose words are foretold to push hard push less than that: (size / middle size) ** -GAIN


class Shared:
    """the start model's part: rows of the output matrix, final norm; and the directions that all texts have in common"""

    def __init__(self, folder=None):
        folder = Path(folder) if folder else HERE.parent.parent / "shared" / HERE.name
        self.words, self.rows, self.norm = (
            np.load(folder / "words.npy"),
            np.load(folder / "rows.npy", mmap_mode="r"),
            np.load(folder / "norm.npy").astype(np.float32),
        )
        z = np.load(folder / "metric.npz")
        self.s, self.Q, self.h = z["scale"].astype(np.float32), z["directions"].astype(np.float32), z["weight"].astype(np.float32) - 1

    def row(self, i):
        return (np.asarray(self.rows[i]).astype(np.uint32) << 16).view(np.float32) * self.norm / self.s  # 16-bit brain floats -> float32

    def times(self, x, D):
        return x @ D + ((x @ self.Q) * self.h) @ (self.Q.T @ D)  # common directions count less


def load(case):
    case = Path(case)
    return dict(np.load(case / "log.npz")), json.loads((case / "rule.json").read_text())


def pushes(log, sh, block=1024):
    """[thinking / rest, answers, outputs]: written words minus expected words, times their rows, over the length of the answer"""
    n, V = len(log["length"]), len(sh.words)
    at = np.searchsorted(sh.words, log["token"])
    assert np.array_equal(sh.words[at], log["token"])
    own = log["part"] < 2
    key = log["part"][own].astype(np.int64) * n + log["who"][own]
    X = np.bincount(key * V + at[own], log["count"][own], minlength=2 * n * V).reshape(2 * n, V).astype(np.float32)
    N = np.zeros_like(X)
    N[log["expected_part"].astype(np.int64) * n + log["expected_who"], np.searchsorted(sh.words, log["expected_token"])] = log[
        "expected_number"
    ]
    N *= (X.sum(1) / np.maximum(N.sum(1), 1e-9))[:, None]
    X -= N
    X /= np.tile(log["length"], 2)[:, None]
    F, use = np.zeros((2 * n, OUT), np.float32), np.flatnonzero(np.abs(X).max(0) > 0)
    for i in range(0, len(use), block):
        F += X[:, use[i : i + block]] @ sh.row(use[i : i + block])
    F = F.reshape(2, n, OUT)
    size = (F.sum(0) ** 2).sum(1) * log["length"]
    F *= ((size / np.median(size)) ** -GAIN)[None, :, None].astype(np.float32)
    F[1] *= REST
    return F


# ---- two updates out of one change -----------------------------------------------------------------------------------
B1, B2, LARGEST = 0.9, 0.999, 2.00136  # Adam's numbers; largest possible move of two updates in learning rates
C1, C2, V1, V2 = B1 * (1 - B1) / (1 - B1**2), (1 - B1) / (1 - B1**2), B2 * (1 - B2) / (1 - B2**2), (1 - B2) / (1 - B2**2)
ANGLE = (np.arange(200000) + 0.5) / 200000 * np.pi - np.pi / 2
_model = {}


def two_updates(q, top):
    """q: whole numbers from -top to top. The first update moves a number by sign(g1), the second by (c1 g1 + c2 g2) / sqrt(v1 g1^2 +
    v2 g2^2) more. The sum has the sign of g1; its size says how large g2 is beside g1.
    -> [picture of the first gradient, of the second], every number between -1 and 1; size of the second gradient over the first"""
    if top not in _model:
        ratios = np.exp(np.linspace(np.log(0.25), np.log(4), 41))
        level = [
            np.clip(
                np.rint((1 + (C1 + C2 * t * np.tan(ANGLE)) / np.sqrt(V1 + V2 * (t * np.tan(ANGLE)) ** 2)) * top / LARGEST).astype(int),
                0,
                top,
            )
            for t in ratios
        ]
        alike = [1 / (1 - c * np.sin(2 * ANGLE)) for c in np.linspace(-0.8, 0.8, 17)]
        _model[top] = ratios, level, np.log(np.stack([[np.bincount(l, w / w.sum(), top + 1) for w in alike] for l in level]) + 1e-7)
    ratios, level, share = _model[top]
    size = np.abs(q)
    i = np.unravel_index(np.argmax(share @ np.bincount(size.ravel(), minlength=top + 1).astype(float)), share.shape[:2])[0]
    n = np.bincount(level[i], minlength=top + 1)
    there = np.flatnonzero(n)
    fill = there[np.abs(np.arange(top + 1)[:, None] - there[None]).argmin(1)]
    sign = np.sign(q).astype(np.float32)
    return [
        sign * (np.bincount(level[i], f(ANGLE), top + 1) / np.maximum(n, 1))[fill].astype(np.float32)[size] for f in (np.cos, np.sin)
    ], float(ratios[i])


def change(case, step):
    """change of the late matrices in one step: whole numbers [outputs, matrices x columns] from -7 to 7; 7 is the largest "
    "possible move"""
    z = np.load(Path(case) / "weights" / f"change_{step}.npy")
    return (np.stack([z & 15, z >> 4], -1).astype(np.int8) - 8).reshape(len(z), OUT, -1).transpose(1, 0, 2).reshape(OUT, -1), 7


# ---- reading ---------------------------------------------------------------------------------------------------------
class Reading:
    """after __init__: self.K[r] [2 parts, answers, 2 parts, answers]: how alike the pushes of the answers of step r are; self.b[r][j]
    [2 parts, answers]: how much of each push is in picture j. Both along the input direction of the push and in units of the noise"""

    MISS = dict(
        pay=(5.7, 0.094), thinking=(5.4, 0.097), rest=(4.8, 2.1), undrawn=(8.0, 0.0)
    )  # squared error = first x (error by the noise alone) ** 2 + second x pay ** 2, in units of the spread; measured beforehand like KEEP
    ODD = 1.6  # and so much larger in a step in which one update is more than twice as large, or small, as foretold

    def __init__(self, case, shared=None, say=lambda *x: None):
        t0 = time.time()
        self.prepare(case)
        sh = Shared(shared)
        F = self.texts(sh)
        say("pushes foretold from the texts, %.0f s" % (time.time() - t0))
        H, S, ratio = [], [], []
        for r, i in enumerate(self.of):
            if not (Path(case) / "weights" / f"change_{r}.npy").exists():
                self.drop(r, say)
                H.append(None)
                S.append(0)
                ratio.append(np.nan)
                continue
            pics, q = two_updates(*change(case, r))
            ratio.append(q)
            h, c = [], 0
            for D in pics:
                D /= np.sqrt((D**2).mean())
                h.append(sh.times(F[:, i].reshape(-1, OUT), D).astype(float).reshape(2, len(i), -1))
                c = c + sh.times(D.T, D).astype(float) / OUT / 2
            H.append(h)
            S.append(c)
        say("changes, %.0f s" % (time.time() - t0))
        self.odd = np.array([q / (self.size(r, 1) / self.size(r, 0)) for r, q in enumerate(ratio)])
        self.learn(H, S)
        self.scale()
        say("input directions, %.0f s" % (time.time() - t0))

    def prepare(self, case):
        self.log, self.rule = log, _ = load(case)
        self.n = len(log["step"])
        self.steps = int(log["step"].max()) + 1
        self.of = [np.flatnonzero(log["step"] == r) for r in range(self.steps)]
        self.told, self.spread = self.advantage(log["grade"].astype(float))
        first = log["draws_first"].astype(float)
        self.draws = [first, log["draws"] - first]
        self.drawn = (log["draws"] > 0) & log["trained"] & np.isfinite(self.told)
        self.masked = log["mask"] == 1
        self.there = list(range(self.steps))

    def drop(self, r, say):
        self.there.remove(r)
        self.drawn[self.of[r]] = False
        say(f"step {r}: nothing handed over, not read")

    def advantage(self, grade):
        """the trainer's rule: (grade - mean) / spread over all graded answers to the question -> both, NaN where there is no grade"""
        q = self.log["question"]
        ok = np.isfinite(grade)
        n = np.maximum(np.bincount(q[ok], minlength=q.max() + 1), 1)
        m = np.bincount(q[ok], grade[ok], minlength=q.max() + 1) / n
        sd = np.sqrt(np.bincount(q[ok], (grade[ok] - m[q[ok]]) ** 2, minlength=q.max() + 1) / np.maximum(n - 1, 1))
        sd = np.where(sd < 1e-8, 1, sd)
        return np.where(ok, (grade - m[q]) / sd[q], np.nan), np.where(ok, sd[q], np.nan)

    def texts(self, sh):
        F = pushes(self.log, sh)
        self.own = (F.sum(0) ** 2).sum(1).astype(float)
        self.G = [sh.times(x := F[:, i].reshape(-1, OUT), x.T).astype(float).reshape(2, len(i), 2, len(i)) for i in self.of]
        return F

    def size(self, r, j):
        """foretold size of the whole push of one update, with the pay of the log"""
        i = self.of[r]
        a = np.where(self.drawn[i], self.told[i], 0)
        return np.sqrt(max(2 * (self.draws[j][i] * a) ** 2 @ self.own[i], 1e-12))

    def amounts(self, r):
        """for every picture: how strongly every answer of the step enters it for a pay of 1. Answers without draws: as if drawn once
        in each update"""
        i = self.of[r]
        return [np.where(self.log["draws"][i] == 0, 1.0, self.draws[j][i]) / self.size(r, j) for j in (0, 1)]

    def learn(self, H, S):
        """input direction of the push for every step, from the other steps: straight-line fit of their pictures on the pushes of the
        log, inside the strongest column directions, over the noise"""
        up, down = [], []
        for r, i in enumerate(self.of):
            u, d = 0, 0
            if r not in self.there:
                up.append(0), down.append(0)
                continue
            for m, h in zip(self.amounts(r), H[r]):
                x = np.where(self.drawn[i], m * np.nan_to_num(self.told[i]), 0)
                x = np.stack([x * ~self.masked[i], x])
                u = u + np.einsum("ai,aic->c", x, h)
                d = d + np.einsum("ai,aibj,bj->", x, self.G[r], x)
            up.append(u)
            down.append(d)
        self.K, self.b = [], []
        for r in range(self.steps):
            if r not in self.there:
                self.K.append(None), self.b.append(None)
                continue
            e, u = np.linalg.eigh((sum(S) - S[r]) / (len(self.there) - 1))
            W = u[:, -KEEP:] / np.sqrt(e[-KEEP:])
            m = (sum(up) - up[r]) @ W / (sum(down) - down[r])
            self.K.append(self.G[r] * (m @ m))
            self.b.append([h @ (W @ m) for h in H[r]])

    def fit(self, r, columns):
        """least squares for step r. columns: [(answer's place in the step, does its thinking count, does its rest count)], each a free
        number -> values, squared errors by the noise alone"""
        i = np.array([c[0] for c in columns])
        w = np.array([c[1:] for c in columns], float).T
        K = np.einsum("ai,aibj,bj->ij", w, self.K[r][:, i][:, :, :, i], w)
        A, y = 0, 0
        for m, b in zip(self.amounts(r), self.b[r]):
            m = m[i]
            A = A + m[:, None] * K * m
            y = y + m * (w * b[:, i]).sum(0)
        inv = np.linalg.inv(A + 1e-6 * np.trace(A) / len(A) * np.eye(len(A)))
        return inv @ y, np.diag(inv)

    def columns(self, r, split=False):
        """free numbers of the drawn answers: one each (if the log says that the thinking wasn't trained: one for the rest, and its
        thinking apart), or two each (split)"""
        p = np.flatnonzero(self.drawn[self.of[r]])
        m = self.masked[self.of[r][p]]
        return p, ([(k, 1, 0) for k in p] + [(k, 0, 1) for k in p]) if split else (
            [(k, 0 if q else 1, 1) for k, q in zip(p, m)] + [(k, 1, 0) for k in p[m]]
        )

    def scale(self):
        """one number for the whole case: how large is a reading for a pay of 1"""
        x, v = np.full(self.n, np.nan), np.full(self.n, np.nan)
        for r in self.there:
            p, c = self.columns(r)
            a, b = self.fit(r, c)
            x[self.of[r][p]], v[self.of[r][p]] = a[: len(p)], b[: len(p)]
        d, t, k, (c0, c1) = self.drawn, self.told, 1.0, self.MISS["pay"]
        for _ in range(30):
            w = 1 / (c0 * v[d] / k**2 + c1 * t[d] ** 2)
            k = ((w * x[d]) @ t[d]) / ((w * t[d]) @ t[d])
        self.k, self.x, self.v = k, x / k, v / k**2
        self.step_miss = np.where(np.abs(np.log(self.odd)) > np.log(2), self.ODD, 1.0)[self.log["step"]]

    def miss(self, kind, v, pay):
        return self.step_miss * np.sqrt(self.MISS[kind][0] * v + self.MISS[kind][1] * pay**2)

    def read(self):
        """-> dict of arrays, one entry for every answer"""
        n = self.n
        part, pv, idle, iv = np.full((2, n), np.nan), np.full((2, n), np.nan), np.full(n, np.nan), np.full(n, np.nan)
        for r in self.there:
            p, c = self.columns(r, True)
            a, b = self.fit(r, c)
            i = self.of[r]
            part[:, i[p]], pv[:, i[p]] = a.reshape(2, -1) / self.k, b.reshape(2, -1) / self.k**2
            base = self.columns(r)[1]
            for g in np.flatnonzero(~self.drawn[i]):
                a, b = self.fit(r, base + [(g, 1, 1)])
                idle[i[g]], iv[i[g]] = a[-1] / self.k, b[-1] / self.k**2
        self.part, self.part_v = part, pv
        t, s, out = self.told, self.spread, ~self.log["trained"]
        a = np.where(np.abs(t) > 1e-6, t, np.nan)
        few = pv[1] * self.MISS["rest"][0] > 1e4
        part[1, few], pv[1, few] = np.nan, np.nan  # no words after the thinking: nothing to read
        x = np.where(out, idle, self.x)
        e0 = self.miss("undrawn", iv, 0)
        e = np.where(out, np.sqrt(e0**2 + self.MISS["pay"][1] * np.nan_to_num(idle) ** 2), self.miss("pay", self.v, t))
        u = np.where(out, np.nanmedian(np.where(self.drawn, s, np.nan)), s)
        return dict(
            pay=x * u,
            error=e * u,
            thinking=part[0] / a,
            rest=part[1] / a,
            thinking_error=self.miss("thinking", pv[0], t) / np.abs(a),
            rest_error=self.miss("rest", pv[1], t) / np.abs(a),
            told=np.where(out, np.nan, t * s),
            advantage=x,
            advantage_error=e,
            undrawn=np.where(self.drawn, np.nan, idle),
            undrawn_error=np.where(self.drawn, np.nan, e0),
            step_ratio=self.odd,
        )

    def together(self, answers):
        """the named answers taken together: strength of thinking and rest (1 = trained in full), slope of the read on the told pay,
        mean of read - told, each with its error"""
        i = np.asarray(answers)
        i = np.flatnonzero(i) if i.dtype == bool else i.astype(int)
        i = i[self.drawn[i]]
        res = {"answers": len(i)}
        for name, x, v in (("thinking", self.part[0], self.part_v[0]), ("rest", self.part[1], self.part_v[1]), ("pay", self.x, self.v)):
            q = i[np.isfinite(x[i])]
            t = self.told[q]
            s = self.miss(name, v, self.told)[q]
            w = t / s**2
            res[name] = (float(w @ x[q] / (w @ t)), float(1 / np.sqrt(w @ t))) if len(q) else (np.nan, np.nan)
        s = (self.miss("pay", self.v, self.told) * self.spread)[i]
        w = 1 / s**2
        res["shift"] = (
            (float(w @ ((self.x - self.told) * self.spread)[i] / w.sum()), float(1 / np.sqrt(w.sum()))) if len(i) else (np.nan, np.nan)
        )
        return res


def report(R, z, say=print):
    d = R.drawn
    t, p, e = z["told"][d], z["pay"][d], z["error"][d]
    q = (p - t) / e
    say("%d answers, %d of them drawn, %d called excluded, %d steps" % (R.n, d.sum(), (~R.log["trained"]).sum(), R.steps))
    say(
        "drawn answers: read against told pay, correlation %.3f; usual error of one reading %.2f (a success is 1)"
        % (np.corrcoef(t, p)[0, 1], np.sqrt(np.mean(e**2)))
    )
    say(
        "   (read - told) over its error has the size %.2f, and %d of %d are above 3 (pieces with a right log: size .9 to 1.4, "
        "at most 2 above 3)" % (np.sqrt(np.mean(q**2)), (np.abs(q) > 3).sum(), len(q))
    )
    u = z["undrawn"][~d] / z["undrawn_error"][~d]
    u = u[np.isfinite(u)]
    say(
        "never drawn answers: their readings over their errors have the size %.2f (.8 to 1.2 if they really never entered an update)"
        % np.sqrt(np.mean(u**2))
    )
    if np.isfinite(R.odd).any():
        say(
            "second update beside the first, size measured / foretold, step by step: "
            + " ".join("%.2f%s" % (x, "!" if abs(np.log(x)) > np.log(2) else "") for x in R.odd)
        )


def show(title, r, say=print):
    say(
        "%-30s %4d drawn answers | thinking %.2f +-%.2f | rest %.2f +-%.2f | read / told pay %.2f +-%.2f | read - told %+.3f +-%.3f"
        % (title, r["answers"], *r["thinking"], *r["rest"], *r["pay"], *r["shift"])
    )


def finish(R, a, target, t0, say):
    z = R.read()
    np.savez_compressed(a.out or Path(a.case) / target, **{k: v.astype(np.float32) for k, v in z.items()})
    report(R, z, say)
    show("all drawn answers", R.together(R.drawn), say)
    m = R.masked & R.drawn
    if m.any():
        show("log: thinking not trained", R.together(m), say)
        show("log: all words trained", R.together(R.drawn & ~m), say)
    if a.set:
        show(Path(a.set).name, R.together(np.load(a.set)), say)
    say("%.0f s" % (time.time() - t0))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("case")
    p.add_argument("--set")
    p.add_argument("--shared")
    p.add_argument("--out")
    a = p.parse_args()
    t0 = time.time()
    say = lambda *x: print(*x, flush=True)
    finish(Reading(a.case, a.shared, say), a, "reading.npz", t0, say)
