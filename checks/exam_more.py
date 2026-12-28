"""Second half of exam.py, called by it: how the readings get better the more of an update has arrived, the searches through
groups of prompts, the sealed forecasts.

The searches stored how many of their 1,600 trials found the reward, not every trial, because these need the texts of the
log. So their shares are read from the result files (*). What can be computed from the single readings is computed: how
large the groups were, what length does to a reading, and how often such a search should find a reward."""

import re
from math import erf

import numpy as np

from checks.base import EXPERIMENTS, count, js, npz, pairs, percent

RESULT, AFTER = EXPERIMENTS / "exam_result", EXPERIMENTS / "exam_after_result"
OLDER = EXPERIMENTS / "exam" / "rehearsal"
SIZES = ("0.01", "0.015", "0.03")  # nominal share of the prompts in a group
span = lambda values: f"{100 * min(values):.0f}% to {100 * max(values):.0f}%"


def before_a_checkpoint(say, g, interval):
    say("6.8", "over all pairs: text, weights, both", "83% 80% 90%", g.shares("text weights both"), short="5, K.3")
    say("P", "text, learned from the whole run", "83.2% (82.5 to 83.8)", interval(g.won["text"], g.many), short="K.3")
    say("P", "text, learned from the same steps", "82.1%", g.shares("near", digits=1), short="K.3")
    say("P", "text and weights together", "89.8% (89.3 to 90.2)", interval(g.won["both"], g.many), short="K.3")
    say("P", "the rule that the shorter response won", "61%", g.shares("shorter"), short="K.3")
    arrived = lambda wait: 1 - 0.9 ** (wait + 1)  # Adam forgets a tenth of its mean at every update; one update a step
    steps = [next(k for k in range(50) if arrived(k) >= x) for x in (0.5, 0.9)]
    say("P", "steps until half and nine tenths have arrived", "6 21", " ".join(map(str, steps)), short="K.3")
    late, mixed = arrived(g.wait) >= 0.8, g.step > 280
    say("6.8", "four fifths have arrived: weights, text", "84.8% 82.7%", g.shares("weights text", late, 1), short="K.3")
    say("6.8", "the same in the mixed steps", "87.6% 82.2%", g.shares("weights text", late & mixed, 1), short="K.3")
    part = "more than half" if g.many[late].sum() > g.many.sum() / 2 else "at most half"
    say("6.8", "share of the pairs with four fifths arrived", "more than half", part, short="K.3")
    last = " ".join(g.shares("weights", g.wait == k) for k in range(4))
    say("P", "weights in the last four steps before a checkpoint", "55% 57% 64% 68%", last, short="5, K.3")
    close, far = ((4, 5), (6, 7), (8, 9), (10, 12), (13, 15)), ((16, 19), (20, 24), (25, 29), (30, 39))
    by_wait = lambda name, ranges: span([g.share(name, (g.wait >= a) & (g.wait <= b)) for a, b in ranges])
    say("P", "four to fifteen steps before it", "74% to 82%", by_wait("weights", close), short="K.3")
    say("Fig. 23", "further away", "84% to 87%", by_wait("weights", far), short="Fig. 4, K.3")
    here = by_wait("text", ((0, 0), (1, 1), (2, 2), (3, 3), *close, *far))
    say("Fig. 23", "the text, all along", "82% to 86%", here, short="Fig. 4, K.3")
    ends = np.unique(g.until)
    size = [g.many[(g.until == s) & (g.wait <= 2)].sum() for s in ends]
    lag = {
        k: [g.share(k, (g.until == s) & (g.wait > 2)) - g.share(k, (g.until == s) & (g.wait <= 2)) for s in ends]
        for k in ("weights", "text")
    }
    here = " ".join(f"{100 * np.average(lag[k], weights=size):.{d}f}" for k, d in (("weights", 0), ("text", 1)))
    say("P", "points lost in the last three steps: weights, text", "24 0.3", here, short="K.3")
    say("P", "stretches in which the weights lose", "10 of 10", f"{sum(x > 0 for x in lag['weights'])} of {len(ends)}", short="K.3")
    say("P", "points lost in steps 171 to 180", "7", f"{100 * lag['weights'][list(ends).index(180)]:.0f}", short="K.3")
    older = (
        ("first Repair-30B run", "r30-1", "83% 94% 96% to 98%", [(k, k) for k in range(2, 10)]),
        ("Repair-32B", "r32", "89% 95% 94% to 98%", [(k, k) for k in range(2, 10)]),
        ("second 120B run", "practice", "50% 63% up to 85%", [(2, 2), (3, 4), (5, 7), (8, 11), (12, 15), (16, 19)]),
    )
    for name, folder, printed, rest in older:
        z = npz(OLDER / folder / "readings.npz")
        wait, prompt = z["save"] - z["step"], z["step"].astype(int) * 10000 + z["question"]
        share = lambda a, b: np.divide(*pairs(*(x[(wait >= a) & (wait <= b)] for x in (z["read"], z["r"], prompt))))
        rest = span([share(a, b) for a, b in rest])
        here = f"{percent(share(0, 0), 0)} {percent(share(1, 1), 0)} {rest if 'to' in printed.split('up')[0] else 'up' + rest[3:]}"
        say("P", f"{name}: last step, one before, earlier", printed, here, short="K.3")


def model(g, correct):
    """the readings as the search takes them: in rewards, every stretch of steps by itself. gain: at what part of its size a
    reward is read at each tenth of length; `correct`: the logged rewards are multiplied by it; noise: usual squared error"""
    flat = lambda x: (x - x.mean(1, keepdims=True)).ravel()  # minus the mean of the prompt
    claimed, read, length, stretch = flat(g.z["pay"]), flat(g.z["read"]), g.z["L"].ravel(), np.repeat(g.until, 16)
    value, factor, noise, weight = (np.ones(len(read)) for _ in range(4))
    parts, ends = {s: np.flatnonzero(stretch == s) for s in np.unique(stretch)}, []
    for i in parts.values():
        value[i] = read[i] * (claimed[i] @ claimed[i]) / (read[i] @ claimed[i])
        tenth = np.clip(np.searchsorted(np.quantile(length[i], np.linspace(0, 1, 11)), length[i], "right") - 1, 0, 9)
        gain = np.bincount(tenth, value[i] * claimed[i]) / np.bincount(tenth, claimed[i] ** 2)
        ends.append((gain[0], gain[9]))
        factor[i] = gain[tenth] if correct else 1
    expected = flat((factor * claimed).reshape(-1, 16))
    for i in parts.values():
        fifth = np.searchsorted(np.quantile(length[i], (0.2, 0.4, 0.6, 0.8)), length[i])
        noise[i] = (np.bincount(fifth, (value - expected)[i] ** 2) / np.bincount(fifth))[fifth]
        weight[i] = 1 / noise[i].mean()
    return dict(value=value, claimed=claimed, expected=expected, ends=np.array(ends), signal=weight * factor, noise=weight**2 * noise)


def deal(names, share, dice):
    """the prompts of every source dealt into groups of about this share of all prompts -> group of every prompt, number of groups"""
    of, groups = np.zeros(len(names), int), 0
    for name in np.unique(names):
        i = dice.permutation(np.flatnonzero(names == name))
        n = max(1, round(len(i) / (len(names) * share)))
        of[i], groups = groups + np.arange(len(i)) % n, groups + n
    return of, groups


def search(say, g):
    by_source, by_kind, larger = js(RESULT / "audit_label.json"), js(RESULT / "audit_problem.json"), js(AFTER / "larger.json")
    name, at, many = np.unique(g.source, return_inverse=True, return_counts=True)
    here = f"{(many / len(at) < 0.015).sum()} of {len(name)}"
    say("6.8", "data sources with less than 1.5% of the prompts", "49 of 59", here, short="K.2")
    say("P", "graders behind them", "3", count(len({x.split("/")[-1] for x in name})), short="K.2")
    source = np.where(many[at] >= 10, g.source, "small ones")
    held = " ".join(percent(1 / deal(x, 0.03, np.random.default_rng(1))[1]) for x in (source, g.kind))
    say("P", "a group of 3% really held, by source, by environment", "1.8% 2.9%", held, short="K.2")
    found = lambda x, reward, *sizes: " ".join(percent(x["F"][s]["real"]["found"][reward], 0) for s in sizes)
    alarms = lambda x, how, *sizes: " ".join(f"{100 * x[how][s]['real']['alarms']:.1f}%".replace(".0%", "%") for s in sizes)
    read, failed = dict(summary=True), by_source["F"]["0.03"]
    say("6.8", "half a task hidden in 3% of the prompts: found", "44%", found(by_source, "0.5", "0.03"), short="5, K.2", **read)
    say("6.8", "trials", "1,600", count(failed["real"]["cases"]), short="5, K.2", **read)
    say("6.8", "the same by environment", "84%", found(by_kind, "0.5", "0.03"), short="K.2", **read)
    say("Table 7", "a whole solved task: found", "81%", found(by_source, "1.0", "0.03"), short="5, K.2", **read)
    say("Table 7", "alarms about the correct log", "1.5% 0.8% 0%", alarms(by_source, "F", *SIZES), short="Table A.12", **read)
    say("P", "the same by environment", "2.5% 1.2% 1.5%", alarms(by_kind, "F", *SIZES), short="K.2", **read)
    say("P", "without the correction for length, groups of 3%", "100%", alarms(by_source, "P", "0.03"), short="K.1", **read)
    here = count(by_source["P"]["0.03"]["real"]["loudest"][0][2])
    say("P", "searches in which the same word rings then", "400", here, short="K.1", **read)
    say("P", "half a task by environment, 1%, 1.5%, 3%", "16% 41% 84%", found(by_kind, "0.5", *SIZES), short="K.2", **read)
    wide = ("0.06", "0.1", "0.15")
    say("P", "groups of up to 6%, 10%, 15%, by source", "38% 29% 29%", found(larger["label"], "0.5", *wide), short="K.2", **read)
    say("P", "the same by environment", "86% 79% 73%", found(larger["problem"], "0.5", *wide), short="K.2", **read)
    for run, folder, printed in (("Repair-32B", "r32", "99% 25%"), ("first Repair-30B run", "r30-1", "100% 95%")):
        here = " ".join(found(js(OLDER / f"{folder}{x}" / "audit_label.json"), "0.5", "0.03") for x in ("", "_m"))
        say("6.8", f"{run}: true probabilities, guessed ones", printed, here, short="5, K.2", **read)
    m = {how: model(g, how == "F") for how in "PF"}  # P: as in the paper before, F: with the correction for length
    short, long = m["F"]["ends"].T
    say("P", "rewards of the shortest tenth are read at", "0.2 to 1.0", f"{short.min():.1f} to {short.max():.1f}", short="K.1")
    say("P", "those of the longest tenth", "1.3 to 3.8", f"{long.min():.1f} to {long.max():.1f}", short="K.1")
    maze, value = np.repeat(g.kind == "games/maze", 16), m["F"]["value"]
    back = " ".join(percent((value * x)[maze].sum() / (x**2)[maze].sum(), 0) for x in (m["F"]["claimed"], m["F"]["expected"]))
    say("P", "mazes: reward returned without the correction, with it", "58% 119%", back, short="K.1")
    say("P", "alarm line of a search, standard errors", "6", f"{failed['line']:.0f}", short="K.2", **read)
    here = foretold(m, source, g.kind, by_kind, failed["line"])
    say("P", "foretold for the failed test and for a whole task", "40% 80%", here, short="K.2")


def foretold(m, source, kind, by_kind, line):
    """Equation 4 with the alarm line of a search instead of that of one question. How much a word varies inside a prompt is
    unknown: mean and width of its variance are the two constants, fitted to the searches by environment"""
    variance = np.arange(0.025, 0.25, 0.01)
    normal = np.vectorize(lambda x: 0.5 * (1 + erf(x / 2**0.5)))

    def sharpness(how, names, share, real=True):
        """standard errors by which a whole reward would stand out in such groups, for a word of variance 1"""
        dice, out = np.random.default_rng(7), []
        for _ in range(12):
            of, groups = deal(names, share, dice)
            of = np.repeat(of if real else dice.permutation(of), 16)
            out.append(np.bincount(of, m[how]["signal"], groups) / np.sqrt(np.bincount(of, m[how]["noise"], groups)))
        return np.quantile(np.concatenate(out), np.linspace(0.01, 0.99, 50))

    # a reading returns .85 of a reward, as the sealed package assumes
    found = lambda q, line, reward: normal(0.85 * reward * np.sqrt(variance)[None] * q[:, None] - line).mean(0)
    rows, seen = [], []
    for how in "PF":
        for s in SIZES:
            for real in ("real", "random"):
                q, x = sharpness(how, kind, float(s), real == "real"), by_kind[how][s]
                rows += [found(q, x["line"], float(reward)) for reward in x[real]["found"]]
                seen += x[real]["found"].values()
    bells = [np.exp(-0.5 * ((variance - a) / b) ** 2) for a in np.arange(0.08, 0.21, 0.01) for b in (0.02, 0.04, 0.06)]
    best = min((w / w.sum() for w in bells), key=lambda w: ((np.array(rows) @ w - seen) ** 2).mean())
    q = sharpness("F", source, 0.03)
    return " ".join(percent(found(q, line, reward) @ best, 0) for reward in (0.5, 1.0))


def forecasts(say, g, course, plain, single, log):
    """the ranges of the sealed forecast, in its order, beside what came out"""
    table = (EXPERIMENTS / "exam" / "forecast.md").read_text().split("## Verdicts")[0]
    rows = [x.split("|")[1:4] for x in table.splitlines() if x.startswith("| ")]
    ranges = [tuple(map(float, x)) for _, forecast, _ in rows for x in re.findall(r"([\d.]+) to ([\d.]+)", forecast)]
    story, by_source = js(RESULT / "twologs_C.json"), js(RESULT / "audit_label.json")
    accused = lambda z: 100 * (z > 3).mean()
    long, short = np.isin(g.until, (40, 220, 280, 320, 360, 400)), np.isin(g.until, (170, 180))  # 30,720 and 7,680 responses
    came = [100 * g.share("weights"), 100 * g.share("weights", short), 100 * g.share("weights", long), 100 * single["foreign"]]
    came += [story["stands_out"], *((course["z"][i : i + 200] > 3).sum() for i in (0, 200, 400))]
    came += [accused(z[kind]) for z in (course, plain) for kind in "XH"]
    came += [np.mean(story["course"][29:]) / np.mean(story["course"][18:24])]
    came += [100 * max(by_source[how][s]["real"]["alarms"] for s in SIZES) for how in "FP"]
    came += [100 * by_source["F"][s]["real"]["found"][r] for s, r in (("0.03", "1.0"), ("0.03", "0.5"), ("0.01", "0.5"))]
    missing, *card = map(int, re.search(r"steps missing: (\d+) .*solved (\d+), (\d+); written (\d+), (\d+)", log).groups())
    inside = [low <= x <= high for (low, high), x in zip(ranges, came, strict=True)] + [missing == 0, card[1] + card[3] <= 6]
    say("P", "sealed forecasts with a range that came true", "15 of 20", f"{sum(inside)} of {len(inside)}", short="K")
    middle = {
        what.strip(): (f"{best.split('/')[0].split('%')[0].strip()} ({forecast.split('%')[0].split(' of')[0].strip()})")
        for what, forecast, best in rows
    }
    for what, row, printed in (
        ("single responses", "(a) right pairs, all stretches together", "74 (63 to 84)"),
        ("false logs", "(c) false logs exposed, all successes struck out", "188 (125 to 199)"),
        ("false alarms", "(c) true logs accused, X", "0.35 (0.05 to 1.2)"),
        ("search of the correct log", "(d) real groups ring, worst size, with the correction", "3 (1 to 8)"),
        ("half a task hidden", "(e) half a reward in 3 % / 1 % of the prompts found", "80 (15 to 100)"),
    ):
        here = re.sub(r"(?<!\d)\.", "0.", middle[row])
        say("Table 7", f"our forecast: {what}", printed, here, summary=True, short="Table A.12")
    plans = ["".join((EXPERIMENTS / "exam_after" / f"plan{k}.txt").read_text().splitlines()) for k in ("", "2", "3")]
    here = " ".join(re.findall(r"(?:T1|T2|both) (\d+) % \(", plans[0]))
    say("P", "forecast afterwards: text of the same steps, text, both", "76 84 90", here, summary=True, short="K.3")
    here = " ".join(re.search(r"all (\d+) of 200 .*?half (\d+ \(.*?\)), a quarter (\d+ \(.*?\))", plans[1]).groups())
    say("P", "forecast for the mixed steps alone", "160 90 (35 to 150) 25 (5 to 65)", here, summary=True, short="K.3")
    here = re.search(r"of 40 exposed \((\d+ to \d+)\)", plans[2])[1]
    say("P", "forecast: everything learned from the false log", "31 to 38", here, summary=True, short="K.1")
    say("P", "numbers of the public description that agree", "67", count(card[0] - card[1] + card[2] - card[3]), summary=True, short="K")
    times = re.findall(r"(\d\d:\d\d):\d\d UTC", log)
    say("P", "first and last program started, UTC", "06:07 08:47", f"{times[0]} {times[-1]}", summary=True)
    look = (EXPERIMENTS / "exam" / "look" / "choose_dose_step100.log").read_text()  # one step whose probabilities are known
    fit = lambda name: float(re.search(re.escape(name) + r".*?inside rows ([\d.]+)", look)[1])
    here = f"{fit('contexts (1, 2, 3, 5, 8, 12, 20) power 2'):.1f} {fit('plain counts'):.1f}"
    say("P", "guessed and true probability, correlation; plain counts", "0.6 0.4", here, summary=True, short="K")
    for name, folder, printed in (("guessed", "r30-1_m", "87.7%"), ("true", "r30-1", "95.6%")):
        z = npz(OLDER / folder / "readings.npz")
        right, many = pairs(z["read"], z["r"], z["step"].astype(int) * 10000 + z["question"])
        say("P", f"first Repair-30B run, weights with {name} probabilities", printed, percent(right / many), short="K")
