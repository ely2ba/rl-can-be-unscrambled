"""Used by checks/one_pass.py: was the model trained on this prompt, on this one response (Section 7.2, Table 8, Figures 26, 27 and 33,
and the paragraphs of Appendix N on one response by itself)."""

from math import erfc, sqrt

import numpy as np

from checks import one_pass_left_out
from checks.base import count, percent
from checks.one_pass_read import ABANDONED, CODING_BEFORE, CODING_LATER, DROPPED, EXAM, FIRST_BEFORE, FIRST_LATER, LEFT_OUT, MARK, NEXT
from checks.one_pass_read import SECOND_BEFORE, SECOND_LATER, hardest, line, next_ones, pushed_down_hard, read, span

CONTROL = {150: ("tests2_150", 150), 170: ("tests2_170", 170), 110: ("coding_110", 110), 120: ("coding_110", 110)}
NEVER = {"Coding-32B": EXAM[:2], "Tests-32B, second run": (ABANDONED[0], *LEFT_OUT)}
USED = (("repair30_recent_used", 130), ("repair30_older_used", 130))
UNTRAINED = (*CODING_BEFORE, *EXAM, *ABANDONED, *FIRST_BEFORE, *SECOND_BEFORE, *LEFT_OUT, *DROPPED, ("repair30_recent_used", 120), *USED)
FAR = (("coding_100", 60), ("coding_110", 60))  # written 40 to 49 and 50 to 59 steps after the checkpoint


def spreads(which, unequal=False):
    """standard deviation of the lifts of every prompt; unequal: only of prompts whose responses had different rewards"""
    r = read(*which)
    groups = [r.prompt == p for p in np.unique(r.prompt)]
    return np.array([r.lift[k].std() for k in groups if not unequal or np.ptp(r.reward[k]) > 1e-6])


def larger(a, b):
    """how often a number of a is larger than one of b"""
    return ((a[:, None] > b) + 0.5 * (a[:, None] == b)).mean()


def prompts(say):
    s = lambda *x: say("7.2", *x)
    for run, printed in (("Coding", "97% to 99%"), ("Tests", "79% to 94%")):
        x = [larger(spreads(own, True), spreads(later)) for name in NEXT if name.startswith(run) for own, later in NEXT[name]]
        s(f"{run}-32B: a used prompt has the larger spread, next checkpoint", printed, span(x))
    later = np.concatenate([spreads(x) for x in {pair[1] for name in NEXT for pair in NEXT[name]}])
    s("spread of prompts from after the checkpoint", "0.6 to 1.5", f"{later.min():.1f} to {later.max():.1f}")
    for what, printed in (("recent", "93% (87% to 98%)"), ("older", "72% (60% to 83%)")):
        used, dropped = (np.ptp(read(f"repair30_{what}_{x}", 130).lift.reshape(-1, 2), axis=1) for x in ("used", "dropped"))
        dice = np.random.default_rng(0)
        drawn = [larger(dice.choice(used, len(used)), dice.choice(dropped, len(dropped))) for _ in range(2000)]
        s(f"Repair-30B, {what} prompts", printed, f"{percent(larger(used, dropped), 0)} ({span(np.quantile(drawn, [0.025, 0.975]))})")
    steps = 131 - read("repair30_older_used", 130).step
    s("Repair-30B, the older prompts: steps before the checkpoint", "53 to 60", f"{steps.min()} to {steps.max()}")
    unused = np.concatenate([spreads(x) for x in (*(x for x in CODING_BEFORE if x[1] > 60), *EXAM[:2])])
    used = np.concatenate([spreads(own, True) for own, _ in NEXT["Coding-32B"]])
    found = (used > np.quantile(unused, 0.99)).sum()
    say("7.4", "used prompts found at one false alarm in 100", "49 of 57", f"{found} of {len(used)}", short="N.6")


def table_8(say):
    printed = {
        "Coding-32B": ("36 of 847 | 32 of 166 | 130 of 148 | 130 of 146", "137 of 847"),
        "Tests-32B, second run": ("34 of 643 | 34 of 279 | 79 of 458 | 68 of 271", "83 of 643"),
        "Tests-32B, first run": ("25 of 725 | 22 of 467 | 100 of 454 | 96 of 372", "18 of 725"),
    }
    cells, below = {}, 0
    for run, (row, upper) in printed.items():
        here, above = np.zeros((4, 2), int), 0
        for which, control in NEXT[run]:
            r, hard = read(*which), hardest(read(*which))
            up, down, mark, low = r.advantage > 1e-6, r.advantage < -1e-6, r.top >= MARK, r.lift < line(control)
            here += [((k & hit).sum(), k.sum()) for k, hit in ((up, mark), (up & hard, mark), (down, low), (down & hard, low))]
            above += (up & (r.lift > line(control, 0.99))).sum()
        cells[run] = here
        cells_ = ("pushed up, at the mark", "hardest, at the mark", "pushed down, below the line", "hardest, below the line")
        for what, paper, (a, b) in zip(cells_, row.split(" | "), here):
            say("Table 8", f"{run}: {what}", paper, f"{a} of {b}", short="Table A.17")
        say("N", f"{run}: pushed up and above a line on the upper side", upper, f"{above} of {here[0][1]}", short="N.3")
    for run, row in (("Coding-32B", "0 | 4 of 857"), ("Tests-32B, second run", "0 | 4 of 582")):
        r = [(read(*x), line(CONTROL[x[1]])) for x in NEVER[run]]
        mark, low, every = sum((x.top >= MARK).sum() for x, _ in r), sum((x.lift < at).sum() for x, at in r), sum(len(x.d) for x, _ in r)
        below += np.array([low, every])
        say("Table 8", f"{run}: never trained on, mark | line", row, f"{mark} | {low} of {every}", short="Table A.17")
    say("7.2", "never trained on and below the line, both runs", "8 of 1,439", f"{below[0]} of {count(below[1])}", short="N.3")
    tests = cells["Tests-32B, first run"] + cells["Tests-32B, second run"]
    say("7.2", "Tests-32B: pushed down and below the line", "1 in 5", f"1 in {tests[2][1] / tests[2][0]:.0f}", short="6")
    up = sum(cells.values())[0]
    say("7.2", "LoRA, next checkpoint: pushed up and reach the mark", "95 of 2,215", f"{up[0]} of {count(up[1])}", short="6")
    say("Table 10", "the same share", "4%", percent(up[0] / up[1], 0))
    down = [cells[run][2][0] / cells[run][2][1] for run in cells]
    say("Table 10", "pushed down and below the line, lowest and highest run", "17% to 88%", span(down))


def repair30(say):
    """the clearest case: all weights are trained, and only on successes"""
    before, r, dropped = read("repair30_recent_used", 120), read("repair30_recent_used", 130), read("repair30_recent_dropped", 130)
    good = r.reward > 0
    reach, end = (r.top[good] >= MARK).sum(), (r.d[good] >= MARK).sum()
    say("Table 8", "Repair-30B: trained successes that reach the mark", "32 of 40", f"{reach} of {good.sum()}", short="6")
    here = f"{(dropped.top >= MARK).sum()} of {len(dropped.d)}"
    say("Table 8", "Repair-30B: responses to dropped prompts that reach it", "0 of 80", here, short="Table A.17")
    far = [(r.top[good] >= x * np.log(10)).sum() for x in (4, 6)]
    say("7.2", "Repair-30B: of these reach ten thousand, one million", "22, 18", f"{far[0]}, {far[1]}", short="N.3")
    say("N", "Repair-30B: end at the mark, reach it", "29, 32", f"{end}, {reach}", short="N.3")
    high, low = (np.append(getattr(before, x), getattr(r, x)) / np.log(10) for x in ("top", "lowest"))
    here = f"{(high > 12).sum()}, {(low < -6).sum()}, {high.max():.0f}"
    say("Fig. 26", "lines above a trillion, below a millionth, highest power of ten", "7, 17, 30", here)


def limit(say):
    """readings of responses that the checkpoint had not been trained on (Figure 33)"""
    groups, who = [], {}
    n = lambda *x: say("N", *x, short="N.3")
    for which in UNTRAINED:
        r = read(*which)
        k = r.reward == 0 if which in USED else np.ones(len(r.d), bool)  # of used prompts: the failures, which got no training
        groups.append((r.top[k], r.d[k], r.lift[k]))
        for i in np.flatnonzero(k):
            who[which[0], i] = who.get((which[0], i), 0) + 1
    top, end, lift = map(np.concatenate, zip(*groups))
    reach = [(x >= MARK).sum() for x, _, _ in groups]
    say("7.2", "readings of so many responses not trained on", "10,146 of 5,723", f"{count(len(top))} of {count(len(who))}", short="6")
    say("7.2", "of these reach the mark", "33, 0.3%", f"{sum(reach)}, {percent(np.mean(top >= MARK))}", short="6")
    n("groups, most readings of one response", "26, 3", f"{len(groups)}, {max(who.values())}")
    n("most that reach the mark in one group", "8 of 480", f"{max(reach)} of {len(groups[int(np.argmax(reach))][0])}")
    n("of all readings end at 100 or more", "0", count((end >= MARK).sum()))
    n("groups whose responses combined exceed 1", "0", count(sum(combined(d) > 0 for _, d, _ in groups)))
    n("636 responses of Coding-32B combined, power of ten", "95", f"{combined(read('coding_100', 110).d):.0f}")
    n("lifts beyond 3, and expected of a normal number", "1.4%, 0.3%", f"{percent(np.mean(abs(lift) > 3))}, {percent(erfc(3 / sqrt(2)))}")
    later = [read(*x) for x in (*CODING_LATER[1:], *FIRST_LATER, *SECOND_LATER)]
    now = [r for name in NEXT for r in next_ones(name)]
    for what, passes, printed in (("next checkpoint", now, "64, 95 of 2,215"), ("more than 30 updates", later, "9, 107 of 4,963")):
        up = [r.advantage > 1e-6 for r in passes]
        ends, reaches = (sum((getattr(r, x)[k] >= MARK).sum() for r, k in zip(passes, up)) for x in ("d", "top"))
        n(f"LoRA, {what}: end at the mark, reach it", printed, f"{ends}, {reaches} of {count(sum(map(sum, up)))}")


def combined(d):
    """log10 of the mean over b = 1/2, 1/4, ... 1/1024 of the product of 1 + b (R - 1) over all responses; R = exp(d)"""
    b = 0.5 ** np.arange(1, 11)[:, None]
    logs = np.logaddexp(np.log1p(-b), np.log(b) + d).sum(1)
    return (np.logaddexp.reduce(logs) - np.log(len(b))) / np.log(10)


def lines(say):
    n = lambda *x: say("N", *x, short="N.3")
    near = [line(x) for x in (("coding_100", 100), ("coding_110", 110), *FIRST_BEFORE[:2], *SECOND_BEFORE)]
    far, controls = [line(x) for x in FAR], {pair[1] for name in NEXT for pair in NEXT[name]}
    n("lines at 0 to 9 updates", "-2.4 to -2.9", f"{max(near):.1f} to {min(near):.1f}")
    n("lines at 40 to 59 updates", "-3.4, -3.7", f"{far[0]:.1f}, {far[1]:.1f}")
    many = [round(len(read(*x).d), -1) for x in (*controls, ("coding_100", 100))]
    n("responses written after a checkpoint, to the nearest ten", "500 to 640", f"{min(many)} to {max(many)}")
    lowest = {x: (read(*x).lift < line(x)).sum() for x in controls}
    n("responses on which a line rests", "5 to 7", f"{min(lowest.values())} to {max(lowest.values())}")
    here = f"{lowest['coding_110', 110]} of {len(read('coding_110', 110).d)}"
    say("Fig. 27", "written after the checkpoint and below the line", "7 of 631", here)
    last = [read(*x) for x in EXAM[3:]]
    n("never trained on, last checkpoint, line of the next one", "3% to 5%", span([np.mean(r.lift < line(CONTROL[110])) for r in last]))
    n("the same with a line from the right distance, at most", "0.8%", percent(max(np.mean(r.lift < at) for r in last for at in far)))
    steps = (
        ("100 to 119", ("coding_100", "coding_110"), far, "59% to 64%"),
        ("80 to 99", ("coding_090", "coding_080"), far[1:], "21% to 34%"),
    )
    for what, names, at, printed in steps:
        x = [np.mean(pushed_down_hard(name, 157) < y) for name in names for y in at]
        n(f"pushed down hardest in steps {what}, found at the last checkpoint", printed, span(x))
    x, at = pushed_down_hard("tests1_100", 140), line(("tests1_130", 100))
    n("Tests-32B, first run: line some 35 updates away, below it", "-4.1, 18 of 260", f"{at:.1f}, {(x < at).sum()} of {len(x)}")


def run(say):
    for part in (prompts, table_8, repair30, limit, lines, one_pass_left_out.left_out):
        part(say)
