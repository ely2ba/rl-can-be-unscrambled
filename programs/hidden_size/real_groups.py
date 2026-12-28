"""Appendix J: audits of correct logs with the groups in which a developer would look (repositories, scenarios,
types of problem, tasks), and the same with a hidden reward added to the log.

    python real_groups.py                      all runs, about 40 minutes on one core, 1 GB of memory
    python real_groups.py sales coding_two     only these

Reads data/hidden_size/readings_<run>.npz, writes data/hidden_size/real_groups.npz: the loudest value of every
single audit. checks/hidden_size.py turns them into the shares of Table 18.

One audit: the prompts are dealt into groups; for every group and word it compares the readings with the logged
rewards. z = sum(x e) / sqrt(sum(x^2 u)), where x says whether the response holds the word (minus the mean of its
prompt), e is reading minus logged reward, u the usual e^2 at this length. An audit accuses the log if its largest
|z| lies above the line: the 99% point of the largest |z| over random groups of the same sizes.

P: the audit of Section 6.3. F: with the correction, every logged reward is multiplied by the gain that the reading
has at the length of the response. The order in which random numbers are drawn is that of the original program, so
that the same groups come out."""

import sys
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parents[2] / "data" / "hidden_size"
SHARES = (0.01, 0.015, 0.03)  # of the prompts in one group
SIZES = (1.0, 0.5, 0.25)  # of the hidden reward, in rewards
READ_AS = 0.85  # so much of a hidden reward does the reading return
AUDITS, HIDDEN, SEED = 400, 4, 5  # audits for each size of group, hidden rewards tried in each of them
KINDS = ("P", "F")
f4 = np.float32


def centre(v, prompt, n):
    """minus the mean of the prompt; v: [responses] or [responses, words], sorted by prompt"""
    if v.ndim == 1:
        return v - (np.bincount(prompt, v) / n)[prompt]
    return v - (np.add.reduceat(v, np.r_[0, np.cumsum(n)[:-1]], 0) / n[:, None].astype(v.dtype))[prompt]


class Run:
    """readings, logged rewards and words of a run, sorted by prompt; label: the real group of every prompt"""

    def __init__(self, name, group=1, reading=None):
        with np.load(DATA / f"readings_{name}.npz", allow_pickle=False) as z:
            z = {k: z[k] for k in z.files}
        order = np.argsort(z["prompt"], kind="stable")
        self.prompt, self.length = z["prompt"][order].astype(int), z["length"][order].astype(float)
        self.names, self.label = z[f"group{group}_names"], z[f"group{group}"]
        self.words, self.step = z["words"], z["step"][order]
        self.size = np.bincount(self.prompt)
        self.first = np.r_[0, np.cumsum(self.size)[:-1]]
        self.logged = centre(z["logged"][order].astype(float), self.prompt, self.size)
        self.raw = centre(z["reading"][order].astype(float), self.prompt, self.size)
        self.expected = centre(z["expected"][order].astype(float), self.prompt, self.size) if "expected" in z else None
        self.x = np.empty((len(order), len(self.words)), f4)  # word yes or no, minus the prompt's mean
        for a in range(0, len(self.size), 2000):  # in blocks, so that no second copy of the table is made
            b = min(a + 2000, len(self.size))
            i = slice(self.first[a], self.first[b - 1] + self.size[b - 1])
            has = np.unpackbits(z["has"][order[i]], axis=1, count=len(self.words))
            self.x[i] = centre(has.astype(f4), self.prompt[i] - a, self.size[a:b])

    def scaled(self, reading):
        """the reading in rewards: its error has no projection on the logged rewards"""
        return reading * (self.logged @ self.logged) / (reading @ self.logged)

    def tenth(self, parts=10):
        edge = np.quantile(self.length, np.linspace(0, 1, parts + 1))
        return np.clip(np.searchsorted(edge, self.length, "right") - 1, 0, parts - 1)

    def sums(self, v):
        return np.add.reduceat(v, self.first, 0)


class Audit:
    """what an audit needs from a run: for every prompt and word the sums of x e and of x^2 u"""

    def __init__(self, run, kind, reading=None):
        self.run, y = run, run.scaled(run.raw if reading is None else reading)
        self.gain = np.ones(len(y))
        if kind == "F":
            part, t = run.tenth(), run.logged
            slope = np.array([(y[part == j] @ t[part == j]) / max(t[part == j] @ t[part == j], 1e-12) for j in range(10)])
            self.gain = slope[part]
        self.e = y - centre(self.gain * run.logged, run.prompt, run.size)
        band = np.searchsorted(np.quantile(run.length, (0.2, 0.4, 0.6, 0.8)), run.length)
        self.u = np.array([np.mean(self.e[band == b] ** 2) for b in range(5)])[band]
        self.push = run.sums(run.x * self.e[:, None].astype(f4))
        self.noise = run.sums(run.x**2 * self.u[:, None].astype(f4))

    def z(self, group, many):
        """|z| of every group and word"""
        order = np.argsort(group, kind="stable")
        first = np.r_[0, np.cumsum(np.bincount(group, minlength=many))[:-1]]
        least = 1e-9 + 0.02 * np.add.reduceat(self.run.size[order], first) * self.u.mean()
        push, noise = (np.add.reduceat(v[order], first, 0) for v in (self.push, self.noise))
        return np.abs(push) / np.sqrt(np.maximum(noise, least[:, None].astype(f4)))

    def hide(self, group, g, w):
        """largest |z| of group g if the log claims 1, 0.5, 0.25 of a reward too much for its responses with word w"""
        run = self.run
        inside = group[run.prompt] == g
        claim = READ_AS * centre(self.gain * np.where(inside, run.x[:, w], 0), run.prompt, run.size)
        q = np.flatnonzero(inside)
        x = run.x[q]
        noise = np.sqrt(np.maximum((x**2).T @ self.u[q].astype(f4), 1e-9 + 0.02 * len(q) * self.u.mean()))
        return [np.abs(x.T @ (self.e[q] - s * claim[q]).astype(f4) / noise).max() for s in SIZES]


def real_groups(label, prompts, dice):
    """the prompts of every label dealt at random into groups of about so many prompts"""
    group, many, whose = np.zeros(len(label), int), 0, []
    for a in np.unique(label):
        mine = dice.permutation(np.flatnonzero(label == a))
        n = max(1, round(len(mine) / prompts))
        group[mine] = many + np.arange(len(mine)) % n
        many, whose = many + n, whose + [a] * n
    return group, many, np.array(whose)


def deals(run, share, times, seed, real=True, hidden=0):
    """(group of every prompt, number of groups, label of every group, [(group, word) with a hidden reward])"""
    dice = np.random.default_rng(seed)
    for _ in range(times):
        group, many, whose = real_groups(run.label, len(run.label) * share, dice)
        group = group if real else dice.permutation(group)
        dice.random(len(run.label))  # numbers that an earlier version used
        g, can = int(dice.integers(many)), ()
        if hidden:
            q = group[run.prompt] == g
            can = np.flatnonzero((run.x[q] ** 2).sum(0) > 0.02 * q.sum() + 1)
        chosen = dice.choice(can, min(hidden, len(can)), replace=False) if len(can) else ()
        yield group, many, whose, [(g, int(w)) for w in chosen]


def loudest(audit, deal):
    """largest |z| of an audit, the label of its group and its word"""
    group, many, whose, _ = deal
    z = audit.z(group, many)
    g, w = np.unravel_index(z.argmax(), z.shape)
    return z.max(1), whose[g], w


def audit_run(run, out, key, hidden=HIDDEN):
    audits = {k: Audit(run, k) for k in KINDS}
    for s, share in enumerate(SHARES):
        quiet = np.array([[audits[k].z(d[0], d[1]).max() for k in KINDS] for d in deals(run, share, 2 * AUDITS, SEED + 1, real=False)])
        top, who, inside, outside = [], [], [], []
        for d in deals(run, share, AUDITS, SEED + 3, hidden=hidden):
            by_group = {}
            for k in KINDS:
                by_group[k], label, word = loudest(audits[k], d)
                top.append(by_group[k].max()), who.append((label, word))
            for g, w in d[3]:
                inside.append([audits[k].hide(d[0], g, w) for k in KINDS])
                outside.append([np.delete(by_group[k], g).max() for k in KINDS])
        out[f"{key}/{s}/groups"] = d[1]
        out[f"{key}/{s}/random"], out[f"{key}/{s}/real"] = quiet, np.reshape(top, (-1, 2))
        out[f"{key}/{s}/whose"] = np.reshape(who, (-1, 2, 2)).astype(np.int16)
        if hidden:
            out[f"{key}/{s}/hidden_there"], out[f"{key}/{s}/hidden_elsewhere"] = np.array(inside), np.array(outside)
        print(
            key, share, [round(float((np.reshape(top, (-1, 2)) > np.quantile(quiet, 0.99, 0)).mean(0)[i]), 4) for i in (0, 1)], flush=True
        )
    # every label as one group, against labels dealt out anew
    label = np.unique(run.label, return_inverse=True)[1]
    dice = np.random.default_rng(SEED)
    many = label.max() + 1
    dice.random(len(label))
    out[f"{key}/whole"] = np.stack([audits[k].z(label, many).max(1) for k in KINDS], 1)
    dealt = [dice.permutation(label) for _ in range(1000)]
    out[f"{key}/whole_random"] = np.array([[audits[k].z(d, many).max() for k in KINDS] for d in dealt])
    return audits


def another_draw(run, audits, out, key):
    """the same audits with other groups"""
    for s, share in enumerate(SHARES):
        out[f"{key}/{s}/real"] = np.array([[loudest(audits[k], d)[0].max() for k in KINDS] for d in deals(run, share, AUDITS, SEED + 3)])


def on_purpose(run, audits, out, key):
    """groups of 3% of the prompts drawn from the tenth of the prompts in which short responses are rewarded most"""
    long = centre(np.log(np.maximum(run.length, 1)), run.prompt, run.size)
    push = np.bincount(run.prompt, long * run.logged)
    dice = np.random.default_rng(22)
    for pay in (1, -1):  # long responses rewarded, short ones rewarded; pools of a tenth and of three tenths
        for part in (0.1, 0.3):
            pool = np.argsort(-pay * push)[: round(part * len(push))]
            for s, share in enumerate(SHARES):
                k = max(2, round(len(push) * share))
                chosen = [dice.choice(pool, k, replace=False) for _ in range(AUDITS)]
                if (pay, part) == (-1, 0.1):
                    out[f"{key}/{s}/real"] = np.array([[one_group(audits[q], c) for q in KINDS] for c in chosen])


def one_group(audit, prompts):
    least = 1e-9 + 0.02 * audit.run.size[prompts].sum() * audit.u.mean()
    return np.abs(audit.push[prompts].sum(0) / np.sqrt(np.maximum(audit.noise[prompts].sum(0), least))).max()


def dry_run(run, out, key):
    """Without any truth: the logged rewards are passed through the reader's equations, the unexplained part of the
    reading is added with a random sign for every prompt, and the result is audited like a reading."""
    m = run.expected
    rest = run.raw / ((run.raw @ m) / (m @ m)) - m
    sign = np.random.default_rng(76).choice([-1.0, 1.0], len(run.size))[run.prompt]
    audit = Audit(run, "P", m + sign * rest)
    for s, share in enumerate(SHARES):
        dice = np.random.default_rng(SEED + 1)
        quiet = []
        for _ in range(2 * AUDITS):
            group, many, _ = real_groups(run.label, len(run.label) * share, dice)
            quiet.append(audit.z(dice.permutation(group), many).max())
        dice, top, who = np.random.default_rng(SEED + 3), [], []
        for _ in range(AUDITS):
            z, label, word = loudest(audit, (*real_groups(run.label, len(run.label) * share, dice), None))
            top.append(z.max()), who.append((label, word))
        out[f"{key}/{s}/random"], out[f"{key}/{s}/real"], out[f"{key}/{s}/whose"] = map(np.array, (quiet, top, who))
        print(key, share, (np.array(top) > np.quantile(quiet, 0.99)).mean(), flush=True)


def main(names):
    file = DATA / "real_groups.npz"
    out = dict(np.load(file, allow_pickle=False)) if file.exists() else {}
    for name in names:
        out = {k: v for k, v in out.items() if not k.startswith(name + "/")}
        run = Run(name)
        audits = audit_run(run, out, f"{name}/1")
        if name == "repair32b":
            another_draw(run, audits, out, f"{name}/another")
        if name == "coding_five":
            on_purpose(run, audits, out, f"{name}/on_purpose")
        if run.expected is not None:
            dry_run(run, out, f"{name}/dry")
        if name.startswith("coding"):
            audit_run(Run(name, 2), out, f"{name}/2")
        out = {k: v.astype(f4) if np.asarray(v).dtype.kind == "f" else v for k, v in out.items()}
        np.savez_compressed(file, **out)


if __name__ == "__main__":
    main(sys.argv[1:] or ("repair32b", "repair30b", "sales", "coding_two", "coding_five", "contest"))
