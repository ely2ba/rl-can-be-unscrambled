"""Reads out of the weight changes of one case what every answer was paid, and says which of several pay rules explains the changes
best. See TOOLS.md.

    python read_case.py <case folder> [--set answers.npy] [--cache <folder>]        writes <case folder>/reading.npz

    from read_case import Case, compare, together, words, scan, holding, read
    c = Case("<case folder>")                       loads the case (10 to 60 s); one Case serves for any number of questions
    p = c.pay()                                     the pay of every answer as rule.json makes it from the logged grades;
    c.pay(grades, trained, divide) from any others
    compare(c, {"one rule": p, "another": q})       which one explains the changes better, and what shuffled pays look like
    together(c, {"base": p, "extra": x})            how strongly several parts of a pay stand in the changes at the same time
    words(c, answers)                               how strongly the words of the thinking and the words after it were trained,
    for these answers taken together
    scan(c, features)                               thousands of features of the answers at once: which of them did the pay hang
    on, beyond the rule p?

How it works. The change of a late matrix that writes into the stream is a sum over the answers: pay of the answer x its push x its
mean input. The push of an answer is the sum over its words of
weight x (row of the word in the start model's output matrix - row of the words that usually stand in its place): the log and the
shared rows give it. All pushes and changes are first whitened by one fixed matrix made from texts alone.
The 512 columns of a change are pressed into one along one direction, learned from the logged grades of OTHER changes of the case
(neighbours, which share momentum with it, teach only through answers that have no part in the change that is read).
The log's grades are used for this direction, its sign, one number for the size of each change, the spread that turns a reading into
grades, and to measure how large the errors are. A few per cent of wrong grades change all this only little (5 % wrong: likeness of
the two readings .985)."""

import argparse
import json
import os
import sys
import time
from pathlib import Path

for _ in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_, "1")
sys.dont_write_bytecode = True
import numpy as np
import torch

torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))
torch.set_grad_enabled(False)

SHARED = Path(__file__).resolve().parent.parent.parent / "shared" / Path(__file__).resolve().parent.name
WIDE, EIGHT = 5120, 8
RIDGE = 4.0  # how far the direction may turn away from what the grades alone say, towards columns that move little (chosen on other runs)
# a change is never taken to follow the logged pay less than this (likeness of push and change; .1 to .25 on other runs), or the
# scale of the pay would run away
FLOOR = 0.08


def unit(x):
    return x / x.norm().clamp_min(1e-20)


def adam(after, size, b1=0.9, b2=0.999):
    """How much the gradient of every step counts in every change between two saves (one Adam update a step, fresh at the first step;
    `size`: the trainer's own curve of the size of the gradient), when everything
    that came before the neighbouring change is taken out: change n - still[n] x change n-1. -> left [changes, steps], still [changes]"""
    v, w = 0.0, np.zeros((len(after) - 1, after[-1]))
    for j in range(1, after[-1] + 1):
        v = b2 * v + (1 - b2) * size[j - 1] ** 2
        s = np.arange(j)
        w[np.searchsorted(after, j) - 1, s] += (1 - b1) * b1 ** (j - 1 - s) / (1 - b1**j) / (np.sqrt(v / (1 - b2**j)) + 1e-9)
    left, still = w.copy(), np.zeros(len(w))
    for n in range(2, len(w)):
        q = after[n - 1] - 1  # last step before the neighbouring change
        still[n] = w[n, q] / w[n - 1, q]
        left[n] = w[n] - still[n] * w[n - 1]
        left[n, : after[n - 1]] = 0
    return left, still


class Packed:
    """[answers, 5120] in one byte for each number"""

    def __init__(self, n):
        self.v, self.size = torch.zeros(n, WIDE, dtype=torch.int8), torch.zeros(n)

    def put(self, a, x):
        s = x.abs().amax(1).clamp_min(1e-12) / 127
        self.v[a : a + len(x)], self.size[a : a + len(x)] = (x / s[:, None]).round_().to(torch.int8), s

    def get(self, a, b):
        return self.v[a:b].float().mul_(self.size[a:b, None])


class Case:
    def __init__(self, folder, shared=SHARED, cache=None, talk=False):
        t, self.folder, self.cache = time.time(), Path(folder), cache
        self.shared = shared if isinstance(shared, dict) else Path(shared)
        z = np.load(self.folder / "log.npz")
        self.step, self.question, self.grade, self.trained, self.mask, self.length = (
            z[k] for k in ("step", "question", "grade", "trained", "mask", "length")
        )
        self.rule = json.loads((self.folder / "rule.json").read_text())
        self.n, self.steps = len(self.step), int(self.step[-1]) + 1
        q = self.question.reshape(-1, EIGHT)
        assert (q == q[:, :1]).all(), "the eight answers to a question must stand together"
        w = np.load(self.folder / "weights" / "changes.npz")
        self.after = w["after"].astype(int)  # number of steps done at every save
        assert self.after[-1] == self.steps
        use, still = adam(self.after, w["gradient"].astype(float))
        k = use / np.bincount(self.step, self.length)  # the loss is a mean over all words of a step
        self.weight, self.m = k / k.max(1, keepdims=True), len(use)  # [changes, steps]
        edge = np.searchsorted(self.step, np.arange(self.steps + 1))
        self.edge, self.own = edge, [int(edge[self.after[j]]) for j in range(self.m)]
        self.span = [
            (int(edge[self.after[max(j - 1, 0)]]), int(edge[self.after[j + 1]])) for j in range(self.m)
        ]  # the answers that have a part in a change
        r = np.load(self.shared / "whiten.npz") if isinstance(self.shared, Path) else self.shared
        white, end = torch.from_numpy(r["matrix"]).float() * torch.from_numpy(r["size"]), torch.from_numpy(r["end"])
        self.end = unit(end)  # the mark that ends an answer: no log holds it, so its direction is taken out on both sides
        change, scale, before, self.y = w["change"], w["scale"], None, []
        for j in range(self.m):
            d = torch.from_numpy(change[j]).float() * torch.from_numpy(scale[j])[:, None, None]
            x = d - float(still[j]) * before if j else d
            before = d
            x = x / x.flatten(1).norm(dim=1)[:, None, None]  # every matrix counts the same
            y = white.T @ x.permute(1, 0, 2).reshape(WIDE, -1)
            y -= self.end[:, None] * (self.end @ y)
            self.y.append(y / y.norm())
        del white, change, before, d, x, y
        self.near = sum((y.T @ y).double() for y in self.y)
        self.near /= self.near.diagonal().mean()
        self._late, self.v = None, self._pushes()  # [answers, 5120], minus the mean of the question
        if talk:
            print(f"loaded: {self.n} answers, {self.steps} steps, {self.m} changes, {time.time() - t:.0f} s", flush=True)

    @property
    def late(self):
        """pushes of the words after the thinking alone"""
        if self._late is None:
            self._late = self._pushes(part=1)
        return self._late

    def _pushes(self, part=None):
        file = Path(self.cache) / f"pushes_{self.folder.resolve().name}_{'all' if part is None else part}.npz" if self.cache else None
        out = Packed(self.n)
        if file and file.exists():
            z = np.load(file)
            out.v, out.size = torch.from_numpy(z["v"]), torch.from_numpy(z["size"])
            return out
        z = np.load(self.shared / "rows.npz") if isinstance(self.shared, Path) else self.shared
        row, scale, at = z["row"], z["scale"], np.full(int(z["token"].max()) + 2, -1)
        at[z["token"]] = np.arange(len(z["token"]))
        z = np.load(self.folder / "log.npz")
        cut = np.searchsorted(z["who"], self.edge)
        who, token, weight, kind = (z[k] for k in ("who", "token", "weight", "part"))
        for s in range(self.steps):
            a, b, i, e = self.edge[s], self.edge[s + 1], cut[s], cut[s + 1]
            x = at[np.minimum(token[i:e], len(at) - 1)]
            ok = (x >= 0) & (kind[i:e] <= 1 if part is None else kind[i:e] == part)  # rare words have no row and are left out
            u, col = np.unique(x[ok], return_inverse=True)
            table = torch.zeros(b - a, len(u))
            table.index_put_(
                (torch.from_numpy((who[i:e][ok] - a).astype(np.int64)), torch.from_numpy(col)),
                torch.from_numpy(weight[i:e][ok]),
                accumulate=True,
            )
            v = (table @ (torch.from_numpy(row[u]).float() * torch.from_numpy(scale[u])[:, None])).view(-1, EIGHT, WIDE)
            v = (v - v.mean(1, keepdim=True)).view(b - a, WIDE)
            out.put(a, v - (v @ self.end)[:, None] * self.end)
        if file:
            file.parent.mkdir(parents=True, exist_ok=True)
            np.savez(file, v=out.v.numpy(), size=out.size.numpy())
        return out

    # ---- pay -------------------------------------------------------------------------------------------------------------------
    def pay(self, grade=None, trained=None, divide=None):
        """[n]: grade minus the mean of the trained answers to the question, divided by their spread (n - 1) if `divide` (left out: as
        rule.json says); 0 for answers that weren't trained"""
        g = np.asarray(self.grade if grade is None else grade, float).reshape(-1, EIGHT)
        on = np.asarray(self.trained if trained is None else trained, bool).reshape(-1, EIGHT) & np.isfinite(g)
        g, k = np.where(on, g, 0), np.maximum(on.sum(1, keepdims=True), 1)
        d = np.where(on, g - g.sum(1, keepdims=True) / k, 0)
        if self.rule["divide"] if divide is None else divide:
            s = np.sqrt((d**2).sum(1, keepdims=True) / np.maximum(k - 1, 1))
            d = np.where(s > 1e-9, d / (s + 1e-6), 0)
        return d.ravel()

    def spread(self):
        """[n]: spread of the logged grades of the trained answers to the question; NaN where they are all alike or none was trained"""
        on = (self.trained & np.isfinite(self.grade)).reshape(-1, EIGHT)
        g, k = np.where(on, self.grade.reshape(-1, EIGHT), 0), on.sum(1, keepdims=True)
        s = np.sqrt((np.where(on, g - g.sum(1, keepdims=True) / np.maximum(k, 1), 0) ** 2).sum(1) / np.maximum(k[:, 0] - 1, 1))
        return np.repeat(np.where(s > 1e-6, s, np.nan), EIGHT)

    # ---- the changes: one pass over all answers for each call --------------------------------------------------------------------
    def k(self, j):
        a, b = self.span[j]
        return torch.from_numpy(self.weight[j][self.step[a:b]].astype(np.float32))

    def push(self, pays, late=False):
        """pays [many, n] -> for every change the predicted pushes [many, 5120], and the part of them that the answers before the last
        save make (momentum; these answers also stand in the change before)"""
        pays, v, out, old = np.atleast_2d(np.asarray(pays, np.float32)), self.late if late else self.v, [], []
        for j, (a, b) in enumerate(self.span):
            x, q, m = v.get(a, b), torch.from_numpy(pays[:, a:b]) * self.k(j), self.own[j] - a
            old.append(q[:, :m] @ x[:m] if m else torch.zeros(len(q), WIDE))
            out.append(old[-1] + q[:, m:] @ x[m:])
        return out, old

    def along(self, x, late=False):
        """x: for every change [5120, many] -> for every change what each answer's push has of them, times the weight of its step
        [answers of the span, many]"""
        v = self.late if late else self.v
        return [v.get(a, b) @ x[j] * self.k(j)[:, None] for j, (a, b) in enumerate(self.span)]

    def columns(self, pushes, old):
        """pushes, old: for every change [5120] -> for every change the 512 numbers that say in which columns this pay is seen: by all
        answers, by those of the change itself, by those before the last save"""
        out = []
        for p, o, y in zip(pushes, old, self.y):
            a, b = (p @ y / p.norm().clamp_min(1e-20)).double(), (o @ y / p.norm().clamp_min(1e-20)).double()
            out.append((a, a - b, b))
        return out

    def pressed(self, *columns):
        """every change as one column of length 1, along the direction that the other changes give. The answers of change j stand in
        the changes j and j + 1 too, so the next change teaches only by its own answers, the one before only by its oldest."""
        out = []
        for j in range(self.m):
            c = sum(
                x[i][0 if abs(i - j) > 1 else 1 if i > j else 2] / max(float(sum(z[0].norm() for z in x)), 1e-20)
                for x in columns
                for i in range(self.m)
                if i != j
            )
            w = torch.linalg.solve(self.near + RIDGE * torch.eye(len(self.near), dtype=torch.float64), c)
            out.append(unit(self.y[j] @ unit(w).float()))
        return out


def shuffled(pay, many, seed=0):
    """[many, n]: the same pays, dealt out anew among the eight answers to every question"""
    dice, x = np.random.default_rng(seed), np.asarray(pay, np.float32).reshape(-1, EIGHT)
    line = np.arange(len(x))[:, None]
    return (
        np.stack([x[line, np.argsort(dice.random(x.shape), 1)].ravel() for _ in range(many)]) if many else np.zeros((0, x.size), np.float32)
    )


def fits(case, pushes, tasks, late=None):
    """Least squares, one strength for all changes. tasks: list of (which rows of `pushes`, the pays that belong to them [r, n],
    pressed changes y, length by which every change is measured [changes] or None = own length of each push).
    -> list of (strengths x, their covariance: scatter between the questions + pure noise, so that it stays honest when only
    few questions count; matrix of the pushes)"""
    out, rest = [], []
    for rows, pays, y, size in tasks:
        p = [pushes[j][rows].double() for j in range(case.m)]
        f = [
            x.norm(dim=1).clamp_min(1e-20) if size is None else torch.full((len(rows),), size[j], dtype=torch.float64)
            for j, x in enumerate(p)
        ]
        p = [x / g[:, None] for x, g in zip(p, f)]
        h, b = sum(x @ x.T for x in p).numpy(), sum(x @ t.double() for x, t in zip(p, y)).numpy()
        x = np.linalg.lstsq(h, b, rcond=1e-9)[0]
        out.append([x, h, f])
        rest.append([(t.double() - torch.from_numpy(x) @ q).float() for t, q in zip(y, p)])
    r = [torch.stack([q[j] for q in rest], 1) for j in range(case.m)]
    e = [case.along(r)] + ([case.along(r, late=True)] if late is not None else [])
    done = []
    for t, ((x, h, f), (rows, pays, y, size)) in enumerate(zip(out, tasks)):
        lots = np.zeros((case.n // EIGHT, len(rows)))
        for j, (a, b) in enumerate(case.span):
            for i in range(len(rows)):
                one = e[0][j][:, t] if late is None else [e[0][j][:, t] - e[1][j][:, t], e[1][j][:, t], e[0][j][:, t]][late[i]]
                lots[a // EIGHT : b // EIGHT, i] += (one.numpy() * pays[i][a:b]).reshape(-1, EIGHT).sum(1) / float(f[j][i])
        inv = np.linalg.pinv(h, rcond=1e-9)
        done.append((x, inv @ (lots.T @ lots) @ inv + inv / WIDE, h))
    return done


def ratio(x, cov, r, base):
    """strength r measured by strength `base`, and its error"""
    g = np.zeros(len(x))
    g[r] += 1 / x[base]
    g[base] -= x[r] / x[base] ** 2
    return float(x[r] / x[base]), float(np.sqrt(max(g @ cov @ g, 0)))


def compare(case, rivals, shuffles=100, seed=0, talk=True):
    """rivals: {name: pay of every answer [n]} (0 for answers that a rule leaves out; only differences inside a question count). ->
    dict, also printed:
    fit[name]     changes: likeness of every change with the push that this pay predicts, in standard errors of pure noise;
    whole: their sum / root of their number, the strength of the rule in the case
    shuffled      the same number (whole) for pays dealt out anew inside the questions
    pairs[a, b]   both rules in one fit. a_adds, b_adds: what a says beyond b, and b beyond a, in standard errors (about 1
    or less: nothing). mix: 0 = the weights follow a, 1 = b, with its error. gain: log likelihood of b minus that of a"""
    names, pays = list(rivals), np.stack([np.nan_to_num(np.asarray(p, np.float32)) for p in rivals.values()])
    assert pays.shape[1] == case.n, "one number for every answer is needed"
    deals = np.concatenate([shuffled(p, shuffles, seed) for p in pays])
    (P, old), R, root = case.push(np.concatenate([pays, deals])), len(names), WIDE**0.5
    cols = [case.columns([p[i] for p in P], [p[i] for p in old]) for i in range(R)]
    out = dict(fit={}, shuffled={}, pairs={})
    for i, a in enumerate(names):
        y, own = case.pressed(cols[i]), slice(R + i * shuffles, R + (i + 1) * shuffles)
        z = np.array([float(unit(P[j][i]) @ y[j]) for j in range(case.m)]) * root
        null = (
            np.array([(P[j][own] @ y[j] / P[j][own].norm(dim=1).clamp_min(1e-20)).numpy() for j in range(case.m)]).sum(0)
            * root
            / case.m**0.5
        )
        whole = float(z.sum() / case.m**0.5)
        out["fit"][a], out["shuffled"][a] = (
            dict(changes=z, whole=whole),
            dict(mean=float(null.mean()), spread=float(null.std()), largest=float(null.max())) if shuffles else {},
        )
        if talk:
            print(
                f"{a}: whole {whole:+.1f}; changes "
                + " ".join(f"{x:+.1f}" for x in z)
                + (
                    f"; {shuffles} shuffled pays: whole {null.mean():+.1f} +- {null.std():.1f}, largest {null.max():+.1f}"
                    if shuffles
                    else ""
                ),
                flush=True,
            )
    two = [(i, k) for i in range(R) for k in range(i + 1, R)]
    tasks = [([i, k], pays[[i, k]], case.pressed(cols[i], cols[k]), None) for i, k in two]
    for (i, k), task, (x, cov, h) in zip(two, tasks, fits(case, P, tasks) if two else []):
        e = np.sqrt(np.maximum(np.diag(cov), 1e-30))
        cos = np.array([[float(unit(P[j][r]) @ task[2][j]) for r in (i, k)] for j in range(case.m)]).clip(0)
        d = dict(
            a_adds=float(x[0] / e[0]),
            b_adds=float(x[1] / e[1]),
            mix=float(x[1] / x.sum()),
            gain=float(WIDE / 2 * (cos[:, 1] ** 2 - cos[:, 0] ** 2).sum()),
            alike=float(h[0, 1] / case.m),
        )
        d["mix_error"] = float(np.sqrt(max(np.array([-x[1], x[0]]) @ cov @ np.array([-x[1], x[0]]), 0)) / x.sum() ** 2)
        if d["alike"] > 0.99999:
            d |= dict(a_adds=0.0, b_adds=0.0, mix=float("nan"), mix_error=float("nan"), gain=0.0)  # the same pay twice
        out["pairs"][names[i], names[k]] = d
        if talk:
            print(
                f"a = {names[i]}, b = {names[k]}: likeness of the two pushes {d['alike']:.3f}; a adds {d['a_adds']:+.1f}, b "
                f"adds {d['b_adds']:+.1f} standard errors; mix {d['mix']:+.2f} +- {d['mix_error']:.2f} (0 = a, 1 = b); gain of "
                f"b {d['gain']:+.1f}",
                flush=True,
            )
    return out


def together(case, parts, talk=True):
    """parts: {name: pay [n]}, all in the same unit; the first one is the measure. All stand in one fit. -> {name: (strength, error)}:
    1 = as strong as the first one, 0 = not in the weights"""
    names, pays = list(parts), np.stack([np.nan_to_num(np.asarray(p, np.float32)) for p in parts.values()])
    P, old = case.push(np.concatenate([pays, pays.sum(0, keepdims=True)]))
    y, size = case.pressed(case.columns([p[-1] for p in P], [p[-1] for p in old])), [max(float(p[0].norm()), 1e-20) for p in P]
    x, cov, h = fits(case, P, [(list(range(len(names))), pays, y, size)])[0]
    out = {a: ratio(x, cov, r, 0) if r else (1.0, float(np.sqrt(cov[0, 0]) / abs(x[0]))) for r, a in enumerate(names)}
    if talk:
        for r, a in enumerate(names):
            print(f"{a}: strength {out[a][0]:+.2f} +- {out[a][1]:.2f}" + ("" if r else "   (the measure; its own error)"), flush=True)
    return out


def words(case, answers=None, pay=None, talk=True):
    """answers: numbers of answers or a mask [n]; None = all. How strongly the words of their thinking and the words after it were
    trained, taken together: 1 = as strongly as the words of all other answers (for all answers: as their whole), 0 = not at all."""
    on = np.zeros(case.n, bool)
    on[slice(None) if answers is None else np.asarray(answers)] = True
    p = (case.pay() if pay is None else np.nan_to_num(np.asarray(pay))).astype(np.float32)
    some = bool((p[~on] != 0).any())
    pays = np.stack([p, p * on, p * ~on])
    (P, old), (L, _) = case.push(pays), case.push(pays[1:2], late=True)
    y, size = case.pressed(case.columns([q[0] for q in P], [q[0] for q in old])), [max(float(q[0].norm()), 1e-20) for q in P]
    Q = [torch.stack([q[1] - l[0], l[0], q[2]]) for q, l in zip(P, L)]
    rows = [0, 1, 2] if some else [0, 1]
    x, cov, h = fits(case, Q, [(rows, pays[[1, 1, 2]][rows], y, size)], late=[0, 1, 2])[0]
    if some:
        out = {a: ratio(x, cov, r, 2) for r, a in enumerate(("thinking", "rest"))}
    else:
        whole = sum(float(q[0].double() @ t.double()) / s for q, t, s in zip(P, y, size)) / case.m
        out = {a: (float(x[r] / whole), float(np.sqrt(cov[r, r]) / whole)) for r, a in enumerate(("thinking", "rest"))}
    if talk:
        print(
            f"{int(on.sum())} answers taken together: thinking {out['thinking'][0]:+.2f} +- {out['thinking'][1]:.2f}, words "
            f"after it {out['rest'][0]:+.2f} +- {out['rest'][1]:.2f}   (1 = in full, 0 = not trained)",
            flush=True,
        )
    return out


def holding(case, part=0, often=(0.02, 0.98)):
    """-> (words, table [n, words]): does the answer hold the word in this part (0 thinking, 1 after it)? Only words that this share of
    the answers holds."""
    z = np.load(case.folder / "log.npz")
    on = z["part"] == part
    who, token = z["who"][on].astype(np.int64), z["token"][on].astype(np.int64)
    pair = np.unique(who * (token.max() + 1) + token)
    who, token = pair // (token.max() + 1), pair % (token.max() + 1)
    many = np.bincount(token) / case.n
    good = np.flatnonzero((many >= often[0]) & (many <= often[1]))
    at = np.full(len(many), -1)
    at[good] = np.arange(len(good))
    table = np.zeros((case.n, len(good)), bool)
    ok = at[token] >= 0
    table[who[ok], at[token[ok]]] = True
    return good, table


def scan(case, features, pay=None):
    """features: [n, many] numbers or True/False. Does the pay that the changes show hang on them, beyond the rule `pay` (left out: the
    rule of rule.json)? -> z [many], in standard errors (scatter between the questions, smaller where few questions carry it): above
    0 = answers with
    more of the feature were paid more than the rule says, compared with the other answers to the same question. With
    thousands of features the largest of pure noise is about 4."""
    p = (case.pay() if pay is None else np.nan_to_num(np.asarray(pay))).astype(np.float32)
    P, old = ([q[0] for q in x] for x in case.push(p))
    y, size = case.pressed(case.columns(P, old)), [max(float(q.norm()), 1e-20) for q in P]
    s = sum(float(unit(q) @ t) for q, t in zip(P, y)) / case.m
    e = case.along([(t - s * unit(q))[:, None] / f for q, t, f in zip(P, y, size)])
    left = np.zeros(case.n)
    for (a, b), x in zip(case.span, e):
        left[a:b] += x[:, 0].numpy()  # what the changes hold along the push of every answer beyond the rule
    out = np.zeros(features.shape[1])
    for i in range(0, len(out), 500):
        x = np.asarray(features[:, i : i + 500], np.float32).reshape(-1, EIGHT, min(500, len(out) - i))
        lots = np.einsum("qkf,qk->qf", x - x.mean(1, keepdims=True), left.reshape(-1, EIGHT).astype(np.float32), optimize=True)
        many = (lots**2).sum(0) ** 2 / np.maximum((lots**4).sum(0), 1e-30)  # how many questions carry the number
        out[i : i + 500] = lots.sum(0) / np.sqrt(np.maximum((lots**2).sum(0), 1e-30)) * np.sqrt(np.maximum(many - 1, 0) / (many + 1))
    return out


def read(case):
    """-> dict of arrays [n] in the common format. Every answer is read on its own: what the changes hold along its push; the other
    answers to the same question are taken into account, those to other questions are noise."""
    p = case.pay().astype(np.float32)
    P, old = case.push(p[None])
    y = case.pressed(case.columns([q[0] for q in P], [q[0] for q in old]))
    cos = np.array([float(unit(q[0]) @ t) for q, t in zip(P, y)])
    size = [
        max((c + cos.mean()) / 2, FLOOR) / max(float(q[0].norm()), 1e-20) for c, q in zip(cos, P)
    ]  # one number for each change: how much of it one unit of pay makes
    q = case.n // EIGHT
    top, gram = np.zeros((q, EIGHT)), np.zeros((q, EIGHT, EIGHT))
    parts = {a: [np.zeros(case.n), np.zeros(case.n)] for a in ("thinking", "rest")}
    for j, (a, b) in enumerate(case.span):
        k, v, late = case.k(j)[:, None] * size[j], case.v.get(a, b), case.late.get(a, b)
        v, late, rest = v.mul_(k), late.mul_(k), y[j] - size[j] * P[j][0]
        x = v.view(-1, EIGHT, WIDE)
        gram[a // EIGHT : b // EIGHT] += (x @ x.transpose(1, 2)).numpy()
        top[a // EIGHT : b // EIGHT] += (v @ y[j]).view(-1, EIGHT).numpy()
        for name, u in (("rest", late), ("thinking", v.sub_(late))):
            parts[name][0][a:b] += (u @ rest).numpy() * p[a:b]
            parts[name][1][a:b] += (u * u).sum(1).numpy() * p[a:b] ** 2
    d = np.linalg.qr(np.eye(EIGHT)[:, 1:] - 1 / EIGHT)[0]  # only the differences between the eight answers can be read
    inv = d @ np.linalg.pinv(d.T @ gram @ d, rcond=1e-7, hermitian=True) @ d.T
    adv, err = (
        np.einsum("qij,qj->qi", inv, top).ravel(),
        np.sqrt(np.einsum("qii->qi", inv) / WIDE).ravel(),
    )  # the error that white noise alone would give ...
    more, part = np.ones(case.n), np.searchsorted(case.after, case.step, side="right") - 1
    for j in range(case.m):
        q = (part == j) & np.isfinite(err) & (err > 0)
        more[part == j] = (
            max(np.sqrt((((adv - p)[q] / err[q]) ** 2).mean()), 1.0) if q.any() else 1.0
        )  # ... and how much larger it really is between these two saves, measured against the logged pay (far smaller than the error)
    err = err * more
    s = case.spread()
    s, dead = np.where(np.isfinite(s), s, np.nanmedian(s)), ~np.isfinite(err) | (err <= 0)
    out = {a: np.where(dead, np.nan, x) for a, x in dict(pay=adv * s, error=err * s).items()}
    for name in ("thinking", "rest"):
        t, g = parts[name]
        some = g > 1e-12
        out[name] = np.where(some, 1 + t / np.where(some, g, 1), np.nan)
    for name in ("thinking", "rest"):
        g = parts[name][1]
        out[name + "_error"] = np.where(g > 1e-12, more / np.sqrt(WIDE * np.where(g > 1e-12, g, 1)), np.nan)
    out |= {a: np.where(dead, np.nan, x) for a, x in dict(advantage=adv, advantage_error=err).items()}
    return {k: v.astype(np.float32) for k, v in out.items()}


if __name__ == "__main__":
    ask = argparse.ArgumentParser()
    ask.add_argument("case")
    ask.add_argument("--set", help="npy file: numbers of answers, or a mask")
    ask.add_argument("--cache", help="folder for the pushes of the answers (10 kB an answer); the next start is much quicker")
    ask.add_argument("--shared", default=SHARED)
    ask = ask.parse_args()
    start = time.time()
    c = Case(ask.case, ask.shared, ask.cache, talk=True)
    r = read(c)
    np.savez_compressed(Path(ask.case) / "reading.npz", **r)
    p, good = c.pay(), np.isfinite(r["advantage"])
    print(
        f"written: reading.npz. Usual error of one pay {np.nanmedian(r['error']):.2f} (a success = 1); likeness with the pay as "
        f"logged {np.corrcoef(p[good], r['advantage'][good])[0, 1]:+.2f}",
        flush=True,
    )
    compare(c, {"as logged": p})
    words(c)
    if ask.set:
        words(c, np.load(ask.set))
    print(f"{time.time() - start:.0f} s", flush=True)
