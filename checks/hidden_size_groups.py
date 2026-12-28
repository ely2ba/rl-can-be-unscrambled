"""Part of hidden_size.py, called by it: what if the auditor's groups of prompts are not those of the mistake? (Appendix G)

From data/hidden_size/groups_first.npz and groups_second.npz: the loudest value of every single audit, by two programs that share
no code, and whether it named the right group and the right word; and readings_<run>.npz for the reason why large groups are
hard in some runs."""

import numpy as np

from checks.base import DATA, npz, percent
from checks.hidden_size_more import Readings, line_of, reached

FOLDER = DATA / "hidden_size"
SETS = (("Coding-32B", "coding"), ("Sales-27B", "sales"), ("Repair-32B", "repair32b"), ("Repair-30B", "repair30b"))
GROUP, WORD = 1, 2  # bits of the arrays "right": the loudest group was a right one, the loudest word was the right one


class Groups:
    """the audits of Appendix G on one set of runs: "match", "half", "quarter", "two", "four" (how the affected prompts lie in
    the auditor's groups), "many" (groups of six sizes at once), "added" (no groups, all prompts added up), "counted"
    (no groups, deviating prompts counted)"""

    def __init__(self, file, name):
        self.z, self.name, self.share = file, name, file[f"{name}/share"]

    def parts(self, cut, what):
        """the audits of every share, one array for each"""
        key = f"{self.name}/{cut}/{what}"
        return np.split(self.z[key], np.cumsum(self.z[key + "_n"])[:-1])

    def lines(self, cut, again=lambda v: v):
        """alarm line for every share; the split cuts have groups of equal size, so theirs is the line of "match" """
        same, no = {"two": "match", "four": "match"}.get(cut, cut), self.z[f"{self.name}/{cut}/share_no"]
        key = f"{self.name}/{same}/untouched"
        if key + "_n" in self.z:
            line = {i: line_of(again(v)) for i, v in zip(self.z[key + "_no"], self.parts(same, "untouched"))}
            return [line[i] for i in no]
        return [line_of(again(self.z[key]))] * len(no)

    def curve(self, cut, right=GROUP, again=lambda v: v):
        """share of the training that is affected, share of the audits that find the reward"""
        if cut.startswith("many"):
            return self.many(cut, right)
        lenient, cut = cut == "lenient", "added" if cut == "lenient" else cut
        share = self.share[self.z[f"{self.name}/{cut}/share_no"]]
        # lenient: the line is the loudest value of the untouched run itself
        lines = [float(self.z[f"{self.name}/lenient"])] * len(share) if lenient else self.lines(cut, again)
        audits = zip(self.parts(cut, "loudest"), self.parts(cut, "right"), lines)
        return share, np.array([again((v > line) & (r & right == right)).mean() for v, r, line in audits])

    def interval(self, cut, right, dice, times=300):
        """95% interval of the needed share: audits and untouched cuts drawn again"""
        again = lambda v: v[dice.integers(len(v), size=len(v))]
        return np.quantile([reached(*self.curve(cut, right, again)) for _ in range(times)], (0.025, 0.975))

    def many(self, cut, right, own_line=True):
        """six sizes of groups at once, each with a line of its own, or all with one"""
        quiet, line = self.z[f"{self.name}/many/untouched"].astype(float), np.ones(6)
        if own_line:  # the last "size" is the whole run at once
            line = np.append(line_of(quiet[:, :5]), line_of(self.z[f"{self.name}/added/untouched"]))
        common, found = line_of((quiet / line).max(1)), []
        for v, r in zip(self.parts(cut, "loudest"), self.parts(cut, "right")):
            best = (v / line).argmax(1)
            found.append((((v / line).max(1) > common) & (r[np.arange(len(r)), best] & right == right)).mean())
        return self.share[self.z[f"{self.name}/{cut}/share_no"]], np.array(found)

    def needed(self, cut, right=GROUP):
        return reached(*self.curve(cut, right))


TABLE_17 = (  # the affected prompts ..., cut, what an audit has to name, the paper's numbers in the order of SETS
    ("are one of the groups", "match", GROUP, ("0.93%", "1.61%", "1.06%", "1.33%")),
    ("are a group of unknown size", "many", GROUP + WORD, ("1.25%", "1.92%", "1.58%", "1.74%")),
    ("fill half of one group", "half", GROUP, ("1.43%", "2.70%", "2.00%", "3.15%")),
    ("fill a quarter of one group", "quarter", GROUP, ("3.14%", "4.17%", "4.65%", "14% or more")),
    ("are split evenly over two groups", "two", GROUP, ("2.28%", "3.81%", "3.08%", "4.97%")),
    ("are split evenly over four groups", "four", GROUP, ("6.4%", "11.3%", "9.8%", "over 25%")),
    ("are scattered, all prompts added up", "added", WORD, ("13.8%", "17.8%", "17.8%", "28.3%")),
)


def table_17(say, sets):
    need = {}
    for what, cut, right, printed in TABLE_17:
        for (name, _), g, paper in zip(SETS, sets, printed):
            share, found = g.curve(cut, right)
            need[name, cut] = value = reached(share, found)
            if np.isfinite(value):
                here = percent(value, len(paper.split(".")[-1]) - 1)
            else:  # even the largest share that was tried does not reach nine of ten
                here = f"{100 * share[-1]:.0f}% or more" if paper.endswith("more") else f"over {100 * share[-1]:.0f}%"
            say("Table 17", f"the affected prompts {what}: {name}", paper, here, short="Table A.10")
    common = " ".join(percent(reached(*g.many("many", GROUP + WORD, own_line=False))) for g in sets)
    say("Table 17", "groups of unknown size, one alarm line for all sizes", "1.2% 1.9% 1.5% 4.9%", common, short="Table A.10")
    return need


def groups(say):
    first, second = npz(FOLDER / "groups_first.npz"), npz(FOLDER / "groups_second.npz")
    sets = [Groups(first, key) for _, key in SETS]
    need = table_17(say, sets)
    row = lambda cut: [need[name, cut] for name, _ in SETS]
    span = lambda v, low, high: f"{100 * min(v):.{low}f}% to {100 * max(v):.{high}f}%"
    say("6.3", "a search through groups of many sizes", "1.3% to 1.9%", span(row("many"), 1, 1), short="I.1")
    say("6.3", "affected prompts fill half of a group", "1.4% to 3.2%", span(row("half"), 1, 1), short="4")
    say("1", "in nine of ten audits, if they fill at least half of a group", "1% to 3%", span(row("match") + row("half"), 0, 0))
    say("6.3", "a quarter of a group, three of the four sets", "3% to 5%", span(sorted(row("quarter"))[:3], 0, 0))
    say("6.3", "scattered over the whole training, all prompts added up", "14% to 28%", span(row("added"), 0, 0), short="4, I.2")
    counted = [g.needed("counted", WORD) for g in sets]
    say("6.3", "scattered, deviating prompts counted", "10% to 22%", span(counted, 0, 0), short="I.2")
    last = sets[3]
    climbs = np.concatenate([last.lines(cut) for cut in ("match", "half", "quarter")])
    say("G", "Repair-30B: the alarm line climbs from, to", "6 to 11", f"{climbs.min():.0f} to {climbs.max():.0f}", short="I.2")
    rest = " and ".join(percent(last.needed(f"{cut}_rest", GROUP + WORD)) for cut in ("half", "quarter"))
    say("G", "Repair-30B, every group against the rest: half, quarter filled", "1.9% and 4.1%", rest, short="I.2")
    exact = []  # among the finds at the needed share: how many name the exact word?
    for (name, _), g in zip(SETS, sets):
        for cut in ("half", "quarter", "two", "four"):
            if np.isfinite(need[name, cut]):
                x, both = g.curve(cut, GROUP + WORD)
                exact.append(np.interp(np.log(need[name, cut]), np.log(x), both) / 0.9)
    say("G", "finds at the needed share that name the exact word", "97% to 100%", span(exact, 0, 0), short="I.2")
    rule_of_thumb(say, need)
    second_program(say, first, second)


def rule_of_thumb(say, need):
    """needed share = share with matching groups / (part of the affected prompts in the group) / (part of the group affected)"""
    off = lambda cuts: max(
        abs(need[name, cut] / (need[name, "match"] * times) - 1)
        for name, _ in SETS[:3]
        for cut, times in cuts
        if np.isfinite(need[name, cut])
    )
    words = lambda v: "about a third" if 0.28 < v < 0.38 else percent(v, 0)
    say(
        "G",
        "rule of thumb, half or a quarter filled: off by at most",
        "about a third",
        words(off((("half", 2), ("quarter", 4)))),
        short="I.2",
    )
    much = [
        need[name, "match"] * times / need[name, cut]
        for name, _ in SETS[:3]
        for cut, times in (("two", 4), ("four", 16))
        if np.isfinite(need[name, cut])
    ]
    say("G", "the same rule, split over two or four groups: too much by", "1.4 to 2.3", f"{min(much):.1f} to {max(much):.1f}", short="I.2")


ONE = [(cut, right) for cut in ("match", "half") for right in (GROUP, GROUP + WORD)] + [(cut, GROUP) for cut in ("quarter", "two", "four")]
SCATTERED = [(cut, WORD) for cut in ("added", "lenient", "scattered2", "scattered6", "scattered24", "scattered96")]


def second_program(say, first, second):
    """The second program calculated the hidden reward into the weights (w) or into the stored readings (r). A number of the first
    one is confirmed if they differ by less than a factor of 1.25 or if their 95% intervals overlap."""
    agree, apart, dice = 0, [], np.random.default_rng(1)
    for name, key in SETS:
        for way in "wr":
            if f"{key}_{way}/share" not in second:
                continue
            one, two = Groups(first, key), Groups(second, f"{key}_{way}")
            pairs = [(cut, *(g.needed(cut, right) for g in (one, two)), right) for cut, right in ONE + SCATTERED]
            for cut, right in (("many", GROUP + WORD), ("many_scattered", WORD)):
                pairs += [(cut, *(reached(*g.many(cut, right, own)) for g in (one, two)), right) for own in (True, False)]
            for cut, a, b, right in pairs:
                if np.isfinite(a) and np.isfinite(b):
                    near = 0.8 <= b / a <= 1.25
                    if not near:
                        (low, high), (low2, high2) = one.interval(cut, right, dice), two.interval(cut, right, dice)
                        near = low <= high2 and low2 <= high
                    agree += near
                    apart += [] if near else [f"{name}, {cut}: {percent(b)} for {percent(a)}"]
    say("G", "numbers of the second program within the sealed margin", "89 of 90", f"{agree} of {agree + len(apart)}", short="I.2")
    say("G", "the exception", "Sales-27B, half: 2.1% for 2.7%", "; ".join(apart), short="I.2")
    signs = Groups(second, "repair30b_signs").needed("quarter"), Groups(second, "repair30b_r").needed("quarter")
    say(
        "G",
        "Repair-30B, quarter filled, errors with random signs",
        "3% instead of 14%",
        "{:.0f}% instead of {:.0f}%".format(*np.multiply(signs, 100)),
        short="I.2",
    )
    weak = [Groups(second, f"{key}_before") for key in ("repair32b", "repair30b")]
    half = " and ".join(percent(g.needed("half")) for g in weak)
    say("G", "strength fixed beforehand, Repair runs, half filled", "4.1% and 8.0%", half, short="I.2")
    share, found = weak[1].curve("added", WORD)
    text = percent(weak[0].needed("added", WORD), 0) + (f" and more than {100 * share[-1]:.0f}%" if found.max() < 0.9 else "")
    say("G", "strength fixed beforehand, Repair runs, scattered", "22% and more than 30%", text, short="I.2")


def length(say):
    """fixed errors: the reading of a response depends on its length, whatever it earned"""
    too_high, words = [], []
    for name in ("coding_two", "repair32b", "repair30b"):
        r = Readings(name)
        tenth, t = np.searchsorted(np.quantile(r.length, np.arange(0.1, 0.95, 0.1)), r.length), r.logged
        columns = [r.centre(tenth == j) for j in range(1, 10)] + [t * (tenth == j) for j in range(10)]  # a constant and a slope
        fit = np.linalg.lstsq(np.stack(columns, 1), r.reading - t, rcond=None)[0]
        error = np.append(0, fit[:9])
        too_high.append((error - np.average(error, weights=np.bincount(tenth))).max())
        held = np.bincount(tenth, r.has().sum(1)) / np.bincount(tenth)
        words.append(held[-1] / held[0])
    say("G", "longest responses are read too high by up to (solved tasks)", "0.07", f"{max(too_high):.2f}", short="I.2")
    say("G", "words that they hold, times those of the shortest", "2 to 3", f"{min(words):.0f} to {max(words):.0f}", short="I.2")
