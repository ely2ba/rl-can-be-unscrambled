"""The strongest program without the weights: which questions did the hidden step ask, and which files do their answers open?

    python rival_questions.py              the 80 hidden steps: 696 of 778 files right, 374 of 543 rare ones
    python rival_questions.py blind        the 16 steps that were read blind: 228 of 267, 115 of 167

Reads   data/lost_step: opened_files.npz, first_run.npz and second_run.npz (questions, successes), names_80_steps.json, blind_16_steps.json
Writes  nothing but the numbers; the files that it picks stand in the two .json files under "questions" and "rival"
Needs   numpy, ten seconds

Both Repair-30B runs go through the same 4,578 questions in nearly the same order, 64 in a step. So the questions of a hidden step can
be worked out from the rest of its own log and from the other run. The program then counts, over all logged answers to each of these
questions, how often trained ones open a file, and names the files with the largest expected number. It names as many files per step as
the weights did. Its constants were chosen on 60 other steps."""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from opened_files import DATA, Files  # noqa: E402

ONE_PASS = 4578
STRENGTH, PRIOR, LEAST = 1.0, 0.5, 1e-4  # how much answers that were not trained on count; how much the run's mean counts; a tie-breaker


class Rival:
    def __init__(self):
        self.files = f = Files()
        self.n, z = len(f.run), f.z
        shape = (self.n, 512)
        self.question, prompt = np.full(shape, -1), np.zeros(shape, int)
        success, self.used, empty = (np.zeros(shape, bool) for _ in range(3))
        for run, name in ((1, "first"), (2, "second")):
            y, mine = np.load(DATA / f"{name}_run.npz"), f.run == run
            self.question[mine], prompt[mine] = y["question"][f.number[mine]], y["prompt"][f.number[mine]]
            for flags, key in ((success, "success"), (self.used, "trained"), (empty, "empty")):
                flags[mine] = np.unpackbits(y[key][f.number[mine]], axis=1)
        # which answers the rule of each run would train on: of prompts with 1 to 7 successes; successes of prompts with fewer than 6
        many, right = np.zeros(shape, int), np.zeros(shape, int)
        for i in range(self.n):
            many[i], right[i] = np.bincount(prompt[i])[prompt[i]], np.bincount(prompt[i], success[i])[prompt[i]].astype(int)
        self.nq = int(self.question.max()) + 1
        self.asked = [set(q.tolist()) for q in self.question]
        table = lambda flag: np.stack([np.bincount(self.question[i][flag[i]], minlength=self.nq) for i in range(self.n)])
        self.many, self.learned = table(self.question >= 0), table(self.used)
        self.rule = {1: table(~empty & (right > 0) & (right < many)), 2: table(~empty & success & (right < 0.75 * many))}
        asked = self.question[z["step"], z["response"]]
        self.order = np.argsort(asked, kind="stable")
        self.at = np.searchsorted(asked[self.order], np.arange(self.nq + 1))
        self.seen_at = {(r, p): {} for r in (1, 2) for p in range(4)}
        for i in range(self.n):
            for p in self.passes(f.run[i], f.number[i]):
                for q in self.asked[i]:
                    self.seen_at[f.run[i], p].setdefault(q, []).append(f.number[i])
        self.memo = {}

    def passes(self, run, step):
        """number of the pass through the questions (two at a border); after its gap the first run is one step ahead"""
        p = 64 * (step - 1) + (64 if run == 1 and step > 50 else 0)
        return {p // ONE_PASS, (p + 63) // ONE_PASS}

    def partner(self, run, step):
        """the step of the other run that asks nearly the same questions"""
        if step < 50:
            return 3 - run, step
        return 3 - run, step + 1 if run == 1 else step - 1 if step > 51 else None

    def candidates(self, run, step):
        """questions that the rest of the pass does not hold -> their distance from the partner step in the other run (9: nowhere near)"""
        if (run, step) not in self.memo:
            i, near = self.files.at[run, step], {}
            known = set().union(*(q for j, q in enumerate(self.asked) if j != i))
            asked = [{q for q, u in self.seen_at[run, p].items() if any(x != step for x in u)} for p in self.passes(run, step)]
            other, s = self.partner(run, step)
            if s is not None:
                for d in (2, -2, 1, -1, 0):
                    if (other, s + d) in self.files.at:
                        near |= dict.fromkeys(self.asked[self.files.at[other, s + d]], d)
            self.memo[run, step] = {q: near.get(q, 9) for q in known - set.intersection(*asked)}
        return self.memo[run, step]

    def chances(self, run, step):
        """question -> chance that the step asked it, from the other steps of the run (at most 40, the nearest)"""
        c, f = self.candidates(run, step), self.files
        has = lambda s: self.partner(run, s)[1] is not None and self.partner(run, s) in f.at
        if not has(step):
            return dict.fromkeys(c, min(1.0, 64 / max(len(c), 1)))
        many, right = dict.fromkeys((-2, -1, 0, 1, 2, 9), 0), dict.fromkeys((-2, -1, 0, 1, 2, 9), 0)
        for s in sorted((s for r, s in f.at if r == run and s != step and has(s)), key=lambda s: abs(s - step))[:40]:
            for q, d in self.candidates(run, s).items():
                many[d] += 1
                right[d] += q in self.asked[f.at[run, s]]
        return {q: (right[d] + 0.1) / (many[d] + 1) for q, d in c.items()}

    def score(self, run, step):
        """expected number of trained answers of the step that open each file; share of the other steps in which it was open"""
        f, z, i = self.files, self.files.z, self.files.at[run, step]
        other, mine = np.arange(self.n) != i, np.flatnonzero((f.run == run) & (np.arange(self.n) != i))
        base, out = f.open[:, mine].mean(1), np.zeros(len(f.path))
        chance = {q: p for q, p in self.chances(run, step).items() if p >= 0.01}
        rule, weight = self.rule[run], np.where(f.run == run, 1.0, 0.5) * other
        mean = rule[mine][self.many[mine] > 0].mean()
        for q, p in chance.items():
            asked = (self.many[:, q] > 0) * weight
            expected = ((rule[:, q] * asked).sum() + PRIOR * mean) / (asked.sum() + PRIOR)  # trained answers to this question
            learned, many = self.learned[other, q].sum(), self.many[other, q].sum()
            rows = self.order[self.at[q] : self.at[q + 1]]
            rows = rows[z["step"][rows] != i]
            if len(rows):
                key = (z["step"][rows].astype(np.int64) * 512 + z["response"][rows]) * len(f.path) + z["path"][rows]
                path, times = np.unique(np.unique(key) % len(f.path), return_counts=True)
                p2, t2 = np.unique(np.unique(key[z["in_view"][rows]]) % len(f.path), return_counts=True)
                seen = np.zeros(len(path))
                seen[np.searchsorted(path, p2)] = t2
                out[path] += p * expected * (seen + STRENGTH * times / max(many, 1)) / (learned + STRENGTH)
        return out + LEAST * base * len(mine), base

    def pick(self, score, allowed, n):
        """the n files with the largest score, every file once"""
        chosen, gone = [], set()
        for i in np.argsort(-np.where(allowed, score, -1), kind="stable"):
            if len(chosen) == n or not allowed[i] or score[i] <= 0:
                break
            if int(i) not in gone:
                chosen.append(int(i))
                gone |= set(self.files.same(self.files.path[i]))
        return chosen


def main(which="names"):
    rival, total = Rival(), np.zeros(4, int)
    f, own = rival.files, rival.files.z["own_script"]
    steps = json.loads((DATA / ("blind_16_steps.json" if which == "blind" else "names_80_steps.json")).read_text())
    hidden = [f.at[x["run"], x["step"]] for x in steps]
    for x, i in zip(steps, hidden):
        score, base = rival.score(x["run"], x["step"])
        if which == "blind":  # here scripts that the model made itself did not count
            common = [f.common(y["file"], x["run"], hidden) for y in x["files"] if y["confidence"] >= 0.8]
            allowed = ~own
        else:
            common, allowed = [f.share(n, i) for n in x["files"]], np.ones(len(base), bool)
        for k, below in enumerate((2.0, 0.05)):
            n = sum(c < below for c in common)
            chosen = rival.pick(score, allowed & (base < below), n)
            total[2 * k : 2 * k + 2] += n, int((f.open[chosen, i] & allowed[chosen]).sum())
        print(f"run {x['run']} step {x['step']}: so far {total[1]} of {total[0]}, rare files {total[3]} of {total[2]}", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:2])
