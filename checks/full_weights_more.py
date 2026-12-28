"""Second half of full_weights.py: single words, the small systems of equations, the rows for reading, the direction, the
equations, the constants and their source lines, and the recipe of Appendix B run on one real interval."""

import sys

import numpy as np

from checks.base import DATA, ROOT, count, js, npz, percent

HERE, PROGRAMS = DATA / "full_weights", ROOT / "programs" / "full_weights"
VARIANTS = (  # "What matters": steps 20 to 30 with one thing changed
    ("counts", "token counts instead of 1 - p", "78%", 0),
    ("same_error", "the same rounding error for all rows", "93.3%", 1),
    ("no_gamma", "no gamma", "94.4%", 1),
    ("one_update", "one update per step", "94.7%", 1),
    ("only_step_A", "of the steps before only step A", "94.8%", 1),
    ("no_common_columns", "no common columns", "94.8%", 1),
    ("divided_by_length", "divided by the number of trained tokens", "95.4%", 1),
)
# Table 13: constant | source lines as printed | file: code that stands on these lines (" , " single lines, " ... " from here to there)
LINES = """
momentum | reader.py:8; full.py:24 | reader.py: .9**lost | full.py: .9 ** (n - step)
updates per step | claim1.py:8; full.py:24 | claim1.py: u=1 if run==3 else 4 | full.py: .9 ** (n - step)
decay of the second moment | reader.py:22; full.py:90 | reader.py: .999**s.u | full.py: usual = np.sqrt(
floor in gamma | reader.py:25; full.py:19,91 | reader.py: floor=.03 | full.py: FLOOR, HALF, HEAD = .3 , + FLOOR)
first step that is read | reader.py:25,28; full.py:80 | reader.py: before=9 , max(1,a-before) | full.py: max(1, a - 4)
projection of a row | head.py:21; full.py:72 | head.py: 1.2e-6); w[e>-15]=0 | full.py: d @ line
intervals solved together | claim1.py:15; full.py:79 | claim1.py: I=solve(run,a,c, | full.py: spans = [(a, a
unknowns | reader.py:28; full.py:47 | reader.py: max(1,a-before) | full.py: mixed, uses =
direction | beta.py:15-21; peek.py:11-14 | beta.py: for z in (0,1): ... np.save(H+"beta.npy" | peek.py: C+=e.T@e ... K=np.concatenate(
rounding error | reader.py:35; full.py:95 | reader.py: noise2=med/ | full.py: / 2048 ** .5, np.array
size of a usual b | reader.py:35; full.py:19,101 | reader.py: sc=np.sqrt( | full.py: HALF, HEAD = .3, .5 , unit = HALF
error from the signal | reader.py:35; full.py:102 | reader.py: sc**2*e2 | full.py: error = np.sqrt(rounding
common columns | reader.py:36,39; full.py:97,103 | reader.py: C=[np.where(ok,1.,0) , np.full(nC,1e-6) | full.py: common = np.stack( , 10 * common]
solver | reader.py:40; full.py:105 | reader.py: for _ in range(it): | full.py: np.linalg.solve(k
"""


def of(part, whole):
    return f"{count(part.sum())} of {count(whole.sum())}"


def won(v, i, j):
    """two solutions that differ only by rounding are a tie, which counts half"""
    tie = np.abs(v[i] - v[j]) <= 1e-9 * np.abs(v).max()
    return np.where(tie, 0.5, v[i] > v[j])


def single_words(say):
    """a word that only one trained response wrote: did its row move the way of the reward?"""
    w = npz(HERE / "words.npz")
    good, up, rare = w["r32_reward"] == 1, w["r32_moved"] > 0, w["r32_push"] > 0.4
    for name, steps, up_paper, down_paper in (
        ("steps 90 to 99", w["r32_save"] == 99, "112 of 124", "110 of 132"),
        ("from step 20 on", w["r32_save"] >= 29, "2,010 of 2,179", "2,574 of 3,061"),
    ):
        q = steps & rare
        say("Fig. 6", f"Repair-32B, {name}: rewarded, rose", up_paper, of(q & good & up, q & good), short="Fig. A.4")
        say("Fig. 6", f"Repair-32B, {name}: unrewarded, sank", down_paper, of(q & ~good & ~up, q & ~good), short="Fig. A.4")
    sure = (w["r32_save"] == 99) & ~rare
    say("Fig. 6", "words that the model had been almost sure to write", "871", count(sure.sum()), short="Fig. A.4")
    say("Fig. 6", "  moved in the direction of the reward", "63%", percent((up == good)[sure].mean(), 0), short="Fig. A.4")
    trace, way = [], w["r32_moved"] * w["r32_rounding"]  # in absolute units, not in rounding errors
    for s in np.unique(w["r32_save"]):
        q = rare & (w["r32_save"] == s)
        trace.append(np.median(way[q & good]) - np.median(way[q & ~good]))
    here = f"{max(trace[:2]) / np.median(trace[2:]):.1f}"
    say("5.1", "trace of a reward in single words, steps 1 to 19 : later", "0.1", here, short="F.1")
    above, moved, unexpected = w["first_above"], w["first_moved"], w["first_push"] >= 0.5
    way = np.where(above, moved > 0, moved < 0)
    here = of(way & above & unexpected, above & unexpected)
    say("B", "Repair-30B, steps 41 to 47: above average, moved up", "113 of 128", here, short="E")
    say("B", "  below average, moved down", "186 of 211", of(way & ~above & unexpected, ~above & unexpected), short="E")
    say("Fig. 4", "  in the direction of the reward", "299 of 339", of(way & unexpected, unexpected))
    say("Fig. 4", "  the 24 words of the graph", "22 of 24", f"{way[w['figure4']].sum()} of {len(w['figure4'])}")
    known = w["first_push"] >= 0.02
    say("B", "  with the words that the model had expected", "399 of 498", of(way & known, known), short="E")


def small_systems(say):
    """Figure 5: one prompt, the words that only its responses pushed, and as many unknowns as responses"""
    x = npz(HERE / "small_systems.npz")
    ends = np.cumsum(x["words"])
    exact, all_, kept, own = [], [], [], []
    for k, end in enumerate(ends):
        push, moved = x["push"][end - x["words"][k] : end].astype(float), x["moved"][end - x["words"][k] : end]
        reward, trained = x["reward"][k], x["trained"][k]
        b, with_small = (np.linalg.lstsq(d, moved, rcond=None)[0] for d in (np.where(push > 0.02, push, 0), push))
        i, j = np.nonzero((reward[:, None] > reward[None]) & (reward[None] >= 0) & trained[:, None] & trained[None])
        has = (push > 0.3).any(0)
        all_.append(won(b, i, j))
        kept.append(won(with_small, i, j))
        own.append(all_[-1][has[i] & has[j]])
        exact.append((own[-1] == 1).all() if len(own[-1]) else np.nan)
        if x["step"][k] == 193 and x["prompt"][k] == 57:
            figure = b, reward, push, moved
    exact, all_, kept, own = np.array(exact), *map(np.concatenate, (all_, kept, own))
    say("Fig. 5", "prompts with at least 14 words of their own", "539", count(len(ends)), short="E")
    say("B", "  with two such responses to compare that own a word", "484", count(np.isfinite(exact).sum()), short="E")
    say("B", "  among these every success above every failure", "277", count(np.nansum(exact)), short="E")
    say("Fig. 5", "  the order is perfect", "57%", percent(np.nanmean(exact), 0))
    say("B", "pairs in the right order", "84.8% of 4,608", f"{percent(all_.mean())} of {count(len(all_))}", short="E")
    say("B", "  both responses have such a word", "87.1% of 3,772", f"{percent(own.mean())} of {count(len(own))}", short="E")
    say("B", "  pushes of 0.02 or less kept", "83.4%", percent(kept.mean()), short="E")
    b, reward, push, moved = figure
    word, text = (x["push"][x["figure5"]] > 0.02), [t.strip() for t in x["figure5_text"]]
    say("Fig. 5", "words of the prompt of step 193", "28", str(len(text)))
    first = np.sort(np.argsort(-b)[:3]) + 1
    say("3.1", "the three highest solutions belong to responses", "3, 5 and 7", "{}, {} and {}".format(*first))
    say("3.1", "the rewarded responses in the log", "3, 5 and 7", "{}, {} and {}".format(*np.flatnonzero(reward) + 1))
    share = reward.mean()
    say("2.1", "advantage of a success and of a failure there", "+0.625, \u22120.375", f"{1 - share:+.3f}, {-share:+.3f}")
    for name, paper in (("faithfully", "7, up"), ("Im", "4, down"), ("cal", "3 and 4, up"), ("specified", "6, up")):
        i = text.index(name)
        who = " and ".join(str(n + 1) for n in np.flatnonzero(word[i]))
        say("3.1", f"responses that pushed '{name}', way of its row", paper, f"{who}, {'up' if moved[i] > 0 else 'down'}")


def rows_for_reading(say):
    """Figure 15: a word that one response alone had in view so far; did its row in the input embedding move?"""
    x = npz(HERE / "input_rows.npz")
    moved, first = x["changed"] > 0, x["run"] == 1
    rule = np.where(first, (x["successes"] > 0) & (x["successes"] < 8), x["succeeded"] & (x["successes"] <= 5))
    say("5.4", "second run, learned from it: rows moved", "2,042 of 2,042", of(moved & rule & ~first, rule & ~first), short="3, D.3")
    say("5.4", "second run, left out: rows moved", "0 of 19,152", of(moved & ~rule & ~first, ~rule & ~first), short="3")
    say("Fig. 15", "first run, learned from it: rows moved", "7,872 of 8,368", of(moved & rule & first, rule & first), short="D.3")
    say("Fig. 15", "first run, not trained on: rows moved", "8 of 10,607", of(moved & ~rule & first, ~rule & first), short="D.3")


def equations(say):
    """Appendix A.1: the direction, and how many equations meet how many unknowns"""
    x, r = npz(HERE / "row_changes.npz"), npz(HERE / "repair30_first.npz")
    fixed, own = x["fixed_direction"], x["own_direction"]
    cosine = np.abs(own @ fixed) / np.linalg.norm(own, axis=1) / np.linalg.norm(fixed)
    starts = np.arange(10, 191, 10)
    other = cosine[starts != 100]
    say("A.1", "cosine with the 18 other intervals", "0.93 to 0.97", f"{other.min():.2f} to {other.max():.2f}", short="D.1")
    part, moved, rows, unknowns, entries = [], [], [], [], []
    for a in starts:
        q = (x["start"] == a) & (x["size"] > 0)
        now = q & x["now"]
        part.append((x["y"][now].astype(float) ** 2).sum() / (x["size"][now].astype(float) ** 2).sum())
        moved.append(x["changed"][now].mean() / 2048)
        rows.append(q.sum())
        unknowns.append(((r["trained"] > 0) & (r["step"] >= a - 9) & (r["step"] <= a + 10)).sum())
        entries.append(x["entries"][a - 9 : a + 11].sum() / 1e6)
    span = lambda v, show: f"{show(min(v))} to {show(max(v))}"
    say("A.1", "share of the squared change along the direction", "0.3% to 0.8%", span(part, percent), short="D.1")
    say("A.1", "numbers of a row that change in ten steps", "3% to 5%", span(moved, lambda v: percent(v, 0)), short="D.1")
    say("3.1", "equations of an interval", "25,000 to 32,000", span(rows, lambda v: count(round(v, -3))), short="3, D.1")
    say("A.1", "responses with loss", "7,400 to 8,700", span(unknowns, lambda v: count(round(v, -2))), short="D.1")
    first, late = x["first_written"], (r["step"] > 10) & (r["step"] <= 110)
    say("A.1", "distinct tokens after 100 steps", "41,800", count(round(((first > 0) & (first <= 110)).sum(), -2)), short="D.1")
    say("A.1", "responses after 100 steps", "40,400", count(round((late & (r["trained"] > 0)).sum(), -2)), short="D.1")
    say("B", "million entries of the design", "4 to 5", span(entries, lambda v: f"{v:.0f}"), short="E")
    say("B", "two matrices of 151,936 rows of 2,048 numbers", "1.2 GB", f"{2 * len(first) * len(fixed) * 2 / 1e9:.1f} GB", short="E")


def source_lines(say):
    """Table 13: on which lines of the programs does the code of every constant stand?"""
    where = lambda file, code: [str(i + 1) for i, line in enumerate((PROGRAMS / file).read_text().splitlines()) if code in line]
    for row in LINES.strip().splitlines():
        name, paper, *places = row.split(" | ")
        here = []
        for place in places:
            file, codes = place.split(": ", 1)
            sign, mark = ("-", " ... ") if " ... " in codes else (",", " , ")
            here.append(f"{file}:" + sign.join(n for code in codes.split(mark) for n in where(file, code)))
        say("Table 13", f"source lines, {name}", paper, "; ".join(here), short="Table A.4")


def recipe(say, raw):
    """the nine points of Appendix B: once from the raw table of steps 11 to 30; and, only read, the results of all 19 intervals"""
    sys.path.insert(0, str(PROGRAMS))
    from recipe import CHANGES, load, score, solve

    x, stored = load(HERE / "interval_20_30.npz"), js(HERE / "recipe.json")
    pairs = score(solve(x)[0], x).sum(0)
    say("B", "the recipe on steps 20 to 30", "94.8% of 2,836", f"{percent(pairs[0] / pairs[1])} of {count(pairs[1])}", short="E")
    for name, what, paper in (
        ("imitation_direction", "along the direction of the imitation run", "94.6%"),
        ("as_written", "along the direction of full.py", "95.7%"),
        ("divided_by_length", "  every push divided by the length of its response", "95.9%"),
    ):
        right, pairs = np.array(stored["all_intervals"][name])[:, 1:].sum(0)
        say("B", f"the recipe on all 19 intervals, {what}", f"{paper} of 42,008", f"{percent(right / pairs)} of {count(pairs)}", summary=True, short="E")
    two = [np.sum(v, 0) for v in stored["counts"].values()]
    here = " and ".join(percent(a / b, 0) for a, b in two)
    say("B", "token counts on two other intervals", "72% and 76%", here, summary=True, short="E")
    for name, what, paper, digits in VARIANTS if raw else ():
        pairs = score(solve(x, **CHANGES[name])[0], x).sum(0)
        say("B", f"steps 20 to 30, {what}", paper, percent(pairs[0] / pairs[1], digits), short="E")


def run(say, raw=False):
    single_words(say)
    small_systems(say)
    rows_for_reading(say)
    equations(say)
    source_lines(say)
    recipe(say, raw)
