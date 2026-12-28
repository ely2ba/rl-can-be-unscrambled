"""How many responses can be missing from a log before the weights show it? (Appendix F, table "How often a gap in the log is noticed")

    python small_gaps.py              all three runs, about ten seconds

Reads   data/lost_step/small_gaps.npz: for every row of the input embedding that moved, which texts hold its word
Writes  nothing but the table

Trained responses are taken out of a complete log. A row that moved although no text of the rest holds its word is an alarm. The
same with whole prompts that the log falsely calls excluded: their responses stay in the log, but as untrained ones.
The draws are those of the study (seed 58), so the numbers of the paper come out to the last digit."""

from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parents[2] / "data" / "lost_step"
RUNS = {"first": 10, "second": 13, "repair32b": 18}  # intervals between checkpoints that are used
SHARES = (0.0001, 0.0002, 0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05)
COUNTS = (1, 2, 3, 5, 7, 10, 15, 20, 30, 40, 50, 70, 100, 150, 200, 300, 500)


class Rows:
    """rows that lose all their texts if some responses go; the texts of a row are who[start : start + many]"""

    def __init__(self, many, who, interval, can_go):
        row = np.repeat(np.arange(len(many)), many)
        possible = np.bincount(row, ~can_go[who], len(many)) == 0
        self.who, self.interval, many = who[possible[row]], interval[possible], many[possible]
        self.end = np.cumsum(many)
        self.first = self.who[self.end - many]
        self.next = self.end - many + 1

    def bare(self, gone):
        """rows without any text left"""
        rows = np.flatnonzero(gone[self.first])
        at, done = self.next[rows], []
        while len(rows):
            over = at == self.end[rows]
            done.append(rows[over])
            rows, at = rows[~over], at[~over]
            left = gone[self.who[at]]
            rows, at = rows[left], at[left] + 1
        return np.concatenate(done) if done else rows


class Log:
    def __init__(self, run):
        with np.load(DATA / "small_gaps.npz", allow_pickle=False) as z:
            z = {k[len(run) + 1 :]: z[k] for k in z.files if k.startswith(run + "_")}
        self.trained, self.prompt, self.repository = z["trained"], z["prompt"].astype(int), z["repository"].astype(int)
        ends = np.arange(9 if run == "repair32b" else 10, 201, 10)
        self.interval, self.intervals = np.searchsorted(ends, z["step"]), RUNS[run]
        self.texts, self.views = ([z[f"{k}_{x}"].astype(int) for x in ("many", "who", "interval")] for k in ("text", "view"))
        self.used = np.flatnonzero(self.trained)  # trained responses
        self.has = np.bincount(self.prompt, self.trained) > 0
        self.prompts = np.flatnonzero(self.has)  # prompts with a trained response
        self.home = np.zeros(len(self.has), int)
        self.home[self.prompt] = self.repository
        self.by_text, self.by_view = Rows(*self.texts, self.trained), Rows(*self.views, self.trained)

    def alone(self, rows, unit, until=None):
        """units (responses or prompts) that hold some row alone: if one of them is missing, it is noticed. until: only rows that
        moved in the intervals before this one"""
        many, who, interval = rows
        if until:
            use = interval < until
            many, who = many[use], who[np.repeat(use, many)]
        start = np.cumsum(many) - many
        low, high = np.minimum.reduceat(unit[who], start), np.maximum.reduceat(unit[who], start)
        return np.unique(low[low == high])

    def draws(self):
        """the draws of the study -> {(kind, number, draws): (share in which the gap is noticed, how many of these have most of
        their bare rows in a wrong interval)}"""
        dice, out = np.random.default_rng(58), {}
        for _ in range(8):  # drawn before for the intervals of the first lines of the table
            dice.integers(len(self.prompts), size=(1000, len(self.prompts)))
        for kind in ("run", "repository", "interval", "prompts", "prompts of a repository", "falsely excluded"):
            responses = kind in ("run", "repository", "interval")
            pool = self.used if responses else self.prompts
            group = {"repository": self.repository[pool], "interval": self.interval[pool]}.get(kind)
            group = self.home[pool] if kind == "prompts of a repository" else group
            parts = None if group is None else [pool[group == g] for g in range(group.max() + 1)]
            shares = list(dict.fromkeys(max(1, round(s * len(pool))) for s in SHARES))
            for number, times in [(m, 200) for m in shares] + [(m, 400) for m in COUNTS if m <= 0.1 * len(pool)]:
                look = responses or (kind == "falsely excluded" and number == round(0.002 * len(pool)) and times == 200)
                if parts:
                    can = [g for g, x in enumerate(parts) if len(x) >= number]
                    if not can:
                        if times == 400:
                            break
                        continue
                    chance = np.array([len(parts[g]) for g in can]) / sum(len(parts[g]) for g in can)
                noticed = wrong = 0
                for _ in range(times):
                    chosen = pool if parts is None else parts[dice.choice(can, p=chance)]
                    chosen = dice.choice(chosen, number, replace=False)
                    if look:
                        gone = np.zeros(len(self.trained), bool)
                        gone[chosen if responses else np.isin(self.prompt, chosen)] = True
                        rows, table = (self.by_text.bare(gone), self.by_text) if responses else (self.by_view.bare(gone), self.by_view)
                        noticed += len(rows) > 0
                        if kind == "interval" and len(rows):
                            wrong += np.bincount(table.interval[rows]).argmax() != self.interval[chosen[0]]
                if look:
                    out[kind, number, times] = noticed / times, wrong
            if kind == "falsely excluded":
                return out


def needed(points, share=0.95):
    """points (number, share noticed) -> number at which `share` of the draws notice the gap"""
    number, seen = np.array(sorted(points)).T
    seen = np.maximum.accumulate(seen)
    j = int(np.argmax(seen >= share))
    return number[0] if j == 0 else float(np.exp(np.interp(share, seen[j - 1 : j + 1], np.log(number[j - 1 : j + 1]))))


def main():
    print("run          trained   one missing   0.2 %    1 %   95 % of draws from   one prompt falsely excluded")
    for run in RUNS:
        log = Log(run)
        draws, n = log.draws(), len(log.used)
        one = len(log.alone(log.texts, np.arange(len(log.trained)))) / n
        out = np.isin(log.prompts, log.alone(log.views, log.prompt)).mean()
        shares = [draws["run", round(s * n), 200][0] for s in (0.002, 0.01)]
        from_ = [
            needed([(m, v[0]) for (k, m, t), v in draws.items() if k == kind and t == 400]) for kind in ("run", "repository", "interval")
        ]
        print(
            f"{run:10} {n:8,} {one:12.1%} {shares[0]:8.1%} {shares[1]:6.0%}   {from_[0]:5.1f} (one repository {from_[1]:.1f}, one interval {from_[2]:.1f}) {out:8.0%}"
        )


if __name__ == "__main__":
    main()
