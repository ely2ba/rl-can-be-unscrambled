"""The best program without the weights on all named files: a forecast from both logs (706 of 778; the weights: 750).

    WORK=<folder> python forecast.py        WORK/names/forecast.json

For every file it estimates the chance that a trained response of the hidden step opened it, by a logistic regression on how common the
file is in the run, in the twenty nearest steps and in the other run, on the questions that the step must have asked, and on the
same step of the other run. The regression learns from thirty other steps of each run. Then it names as many files as the weights did.

Reads   WORK/names: names.txt.gz, table.npz, ask.npz, touch.npz, prompts.npz, kinds.npz, steps_of_table.json (name_tables.py), judged_*.json
        (judge.py: how many files the weights had named); WORK/library, WORK/logs
Writes  one entry per step: picks = the named files, opened or not, share of the other steps that opened them
Needs   numpy, 3 GB of memory, five minutes"""

import gzip
import json

import numpy as np

from tables import ASKED, NAMES, RUN, WORK, used

ONE_PASS = 4578  # questions that both runs go through, 64 in a step
SET_BEFORE = {1: (67, 90, 122, 164), 2: (22, 44, 81, 113)}  # the eight steps on which the naming program was set


def same(a, b):
    """equal, or (files) one path is the end of the other and the shorter one has at least two parts"""
    if a == b:
        return True
    if not (a.startswith("file ") and b.startswith("file ")):
        return False
    x, y = ("/" + p[5:].strip("/") for p in (a, b))
    short, long = sorted((x, y), key=len)
    return long.endswith(short) and min(x.count("/"), y.count("/")) > 1


class World:
    def __init__(self):
        self.names = gzip.open(NAMES / "names.txt.gz", "rt").read().split("\n")
        self.number = {x: i for i, x in enumerate(self.names)}
        self.steps = [tuple(x) for x in json.loads((NAMES / "steps_of_table.json").read_text())]
        self.at, self.L = {x: i for i, x in enumerate(self.steps)}, len(self.steps)
        self.run, self.step = np.array(self.steps).T
        load = lambda name: {k: v.astype(np.int64) for k, v in np.load(NAMES / f"{name}.npz").items()}
        t, self.ask, self.touch, kinds, prompts = (load(k) for k in ("table", "ask", "touch", "kinds", "prompts"))
        k, n = t["tr"] > 0, len(self.names)
        self.rows = t["st"][k], t["nm"][k], t["tr"][k]
        is_file, self.tail, self.memo = np.array([x.startswith("file ") for x in self.names]), {}, {}
        for i in np.flatnonzero(is_file):
            p = self.names[i][5:].strip("/").split("/")
            if len(p) > 1:
                self.tail.setdefault("/".join(p[-2:]), []).append(i)
        self.files = np.flatnonzero((np.bincount(self.rows[1], minlength=n) > 0) & is_file)
        self.pos = np.full(n, -1)
        self.pos[self.files] = np.arange(len(self.files))
        exact, q = np.zeros((len(self.files), self.L), bool), self.pos[self.rows[1]] >= 0
        exact[self.pos[self.rows[1][q]], self.rows[0][q]] = True
        self.open = exact.copy()  # by a trained response, under any path of the same file
        for j, i in enumerate(self.files):
            a = self.like(self.names[i])
            if len(a) > 1:
                self.open[j] = exact[a].any(0)
        self.viewers = np.zeros((len(self.files), self.L), np.int32)
        self.viewers[self.pos[self.rows[1][q]], self.rows[0][q]] = self.rows[2][q]
        self.folder = kinds["folder"] > 0
        self.made, self.other = (np.bincount(self.touch["nm"], self.touch[k], n) for k in ("made", "other"))
        self.questions = [set(prompts["ph"][prompts["st"] == i].tolist()) for i in range(self.L)]

    def like(self, name):
        """places of all opened files that are the same file"""
        if name not in self.memo:
            out, p = {self.number[name]} if name in self.number else set(), name[5:].strip("/").split("/")
            if len(p) > 1:
                out |= {i for i in self.tail.get("/".join(p[-2:]), []) if same(self.names[i], name)}
            a = self.pos[np.array(sorted(out), int)]
            self.memo[name] = a[a >= 0]
        return self.memo[name]

    def own_scripts(self, st):
        """files that the model made itself, seen from the other steps"""
        q, made, other = self.touch["st"] == st, self.made.copy(), self.other.copy()
        np.subtract.at(made, self.touch["nm"][q], self.touch["made"][q])
        np.subtract.at(other, self.touch["nm"][q], self.touch["other"][q])
        return (made >= other) & (made > 0)

    def candidates(self, run, s, st):
        """questions that the hidden step may have asked: those that the rest of its pass does not hold, near the same step of the other run"""
        first, last = 64 * (s - 1), 64 * s
        passes, of = {first // ONE_PASS, (last - 1) // ONE_PASS}, lambda u: {64 * (u - 1) // ONE_PASS, (64 * u - 1) // ONE_PASS}
        known = set().union(*(q for i, q in enumerate(self.questions) if i != st))
        mine = [(u, self.questions[i]) for i, (r, u) in enumerate(self.steps) if r == run and u != s]
        asked = set.intersection(*(set().union(*(q for u, q in mine if e in of(u))) for e in passes))
        near = [self.questions[self.at[3 - run, u]] for u in range(s - 2, s + 3) if (3 - run, u) in self.at]
        c = known - asked
        return c & set().union(*near) if len(near) == 5 or (near and s <= 3) else c


class Expected:
    """expected number of trained responses that open a file, if a step asks certain questions"""

    def __init__(self, world):
        self.w, rows = world, []
        for i, (r, s) in enumerate(world.steps):
            with np.load(WORK / f"library/{RUN[r]}_{s:03d}.npz") as z:
                tr, g, own, right = z["trained"], z["g"].astype(int), z["own"], z["right"]
            h = np.load(WORK / f"logs/own_{r}_{s:03d}.npz")["ph"]
            one, two = used(1, right, g, own), used(2, right, g, own)
            for q in np.unique(h):
                k = h == q
                rows.append((i, int(q), int(k.sum()), int(tr[k].sum()), int(one[k].sum()), int(two[k].sum())))
        self.st, prompt, self.n, self.t, one, two = np.array(rows, np.int64).T
        self.would, self.all = {1: one, 2: two}, np.unique(prompt)
        self.q = np.searchsorted(self.all, prompt)
        k = world.pos[world.ask["nm"]] >= 0
        self.x = {name: v[k] for name, v in world.ask.items()}
        self.x["f"], self.x["q"] = world.pos[self.x["nm"]], np.searchsorted(self.all, self.x["ph"])

    def score(self, run, st, questions):
        x, nq, nf = self.x, len(self.all), len(self.w.files)
        c = np.zeros(nq, bool)
        c[np.searchsorted(self.all, np.array(sorted(questions)))] = True
        u, k = (self.st != st) & c[self.q], (x["st"] != st) & c[x["q"]]
        would, of = self.would[run], self.w.run[self.st]
        base, weight = would[(of == run) & (self.st != st)].mean(), np.where(of[u] == run, 1.0, 0.5)
        mean = (np.bincount(self.q[u], would[u] * weight, nq) + base) / (np.bincount(self.q[u], weight, nq) + 1)
        learned, many = np.bincount(self.q[u], self.t[u], nq), np.bincount(self.q[u], self.n[u], nq)
        v, at = np.unique(x["q"][k] * nf + x["f"][k], return_inverse=True)
        seen, any_ = np.bincount(at, x["t"][k]), np.bincount(at, x["n"][k])
        q, f = v // nf, v % nf
        return np.bincount(f, mean[q] * (seen + any_ / np.maximum(many[q], 1)) / (learned[q] + 1), nf)


def features(world, expected, run, s):
    """one line of numbers per file; opened in the step or not; share of the other steps; how many of them"""
    st, L = world.at[run, s], world.L
    other = np.arange(L) != st
    mine = np.flatnonzero((world.run == run) & other)
    near, far = mine[np.argsort(np.abs(world.step[mine] - s), kind="stable")[:20]], np.flatnonzero(world.run != run)
    pop, bad = world.open[:, mine].sum(1).astype(float), (world.folder | world.own_scripts(st))[world.files]
    C = world.candidates(run, s, st)
    scale = min(1.0, 66.0 / max(1, len(C)))  # more candidates than questions of a step
    k = (world.ask["st"] != st) & np.isin(world.ask["ph"], np.array(sorted(C)))
    anyone = scale * np.bincount(world.ask["nm"][k], world.ask["n"][k], len(world.names))[world.files]
    odds = lambda c, n: np.log(c + 0.5) - np.log(n - c + 0.5)
    p1, p2, p3 = odds(pop, len(mine)), odds(world.open[:, near].sum(1), 20), odds(world.open[:, far].sum(1), len(far))
    l1, l2 = np.log(scale * expected.score(run, st, C) + 1e-3), np.log(anyone + 0.3)
    twin, one = world.at.get((3 - run, s)), np.ones(len(pop))
    v = np.log1p(world.viewers[:, twin]) if twin is not None else 0 * one
    x = np.stack([one, p1, p2, p3, l1, l2, v, one * (twin is not None), p1 * p1, l1 * l1, p1 * l1, bad.astype(float), bad * p1], 1)
    return x, world.open[:, st].astype(float), pop, len(mine)


def fit(X, y, ridge=1e-3):
    """logistic regression"""
    mu, sd = X.mean(0), X.std(0)
    mu[0], sd[0] = 0, 1
    sd[sd == 0] = 1
    Z, b = (X - mu) / sd, np.zeros(X.shape[1])
    for _ in range(40):
        p = 1 / (1 + np.exp(-(Z @ b)))
        g = Z.T @ (y - p) - ridge * len(y) * np.r_[0, b[1:]] * 1e-2
        H = (Z * (p * (1 - p))[:, None]).T @ Z + np.diag(np.r_[1e-9, np.full(len(b) - 1, ridge * len(y) * 1e-2)])
        d = np.linalg.solve(H, g)
        b += d
        if np.abs(d).max() < 1e-7:
            break
    return lambda X_: 1 / (1 + np.exp(-(((X_ - mu) / sd) @ b)))


def pick(world, score, tie, n):
    """the n files with the largest score, every file once"""
    ok, chosen, gone = np.flatnonzero(score > 0), [], set()
    for j in ok[np.lexsort((-tie[ok], -score[ok]))].tolist():
        if len(chosen) == n:
            break
        if j not in gone:
            chosen.append(j)
            gone |= set(world.like(world.names[world.files[j]]).tolist())
    return chosen


def main():
    world, dice = World(), np.random.default_rng(8003)
    expected, model, out = Expected(world), {}, []
    judged = [o for lot in ("test", "second1", "second2") for o in json.loads((NAMES / f"judged_{lot}.json").read_text())]
    taken = {(r, s) for lot in ASKED.values() for r in lot for s in lot[r]} | {(r, s) for r, v in SET_BEFORE.items() for s in v}
    for r in (1, 2):
        free = [
            s for s in range(1, 191 if r == 1 else 121) if (r, s) not in taken and (r, s) in world.at and not (r == 1 and 41 <= s <= 60)
        ]
        X, y = [], []
        for s in sorted(dice.choice(free, 30, replace=False).tolist()):
            x, opened, pop, _ = features(world, expected, r, s)
            k = (pop > 0) | (x[:, 4] > np.log(2e-3))
            X.append(x[k])
            y.append(opened[k])
        model[r] = fit(np.concatenate(X), np.concatenate(y))
    for o in judged:
        r, s = o["run"], o["step"]
        n = sum(x["kind"] == 1 and x["tier"] == 1 for x in o["texts"]["named"])
        x, opened, pop, others = features(world, expected, r, s)
        chance = np.where((pop > 0) | (x[:, 4] > np.log(2e-3)), model[r](x), 0)
        chosen = [[world.names[world.files[i]], bool(opened[i]), float(pop[i] / others)] for i in pick(world, chance, pop, n)]
        out.append(dict(run=r, step=s, picks=chosen))
        print(RUN[r], s, sum(c[1] for c in chosen), "of", n, flush=True)
    (NAMES / "forecast.json").write_text(json.dumps(out))
    print("right", sum(c[1] for o in out for c in o["picks"]), "of", sum(len(o["picks"]) for o in out))


if __name__ == "__main__":
    main()
