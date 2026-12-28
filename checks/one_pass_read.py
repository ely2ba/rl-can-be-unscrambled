"""Used by checks/one_pass.py: the lift of a response, right pairs, intervals, and the two tables of all passes (Tables 22 and 23).

From: data/one_pass/passes. For every token of a response they hold the log-probability in the log and by how much the one of the
later checkpoint is larger. Everything else follows from these two numbers and the logged rewards."""

from functools import lru_cache
from types import SimpleNamespace

import numpy as np

from checks.base import DATA, count, npz, percent

HERE, CAP, MARK = DATA / "one_pass", 100, np.log(100)
UPDATES = {"repair30": 4, "repair32": 8}  # updates of the optimizer in one step; LoRA runs: 1

NEXT = {  # the passes of the next checkpoint in the LoRA runs, each with the pass that shows where untrained responses lie
    "Coding-32B": ((("coding_100", 110), ("coding_110", 110)), (("coding_110", 120), ("coding_110", 110))),
    "Tests-32B, second run": ((("tests2_140", 150), ("tests2_150", 150)), (("tests2_160", 170), ("tests2_170", 170))),
    "Tests-32B, first run": ((("tests1_100", 110), ("tests1_110", 110)), (("tests1_110", 120), ("tests1_120", 120))),
}
EXAM = (("coding_exam_100", 110), ("coding_exam_110", 120), ("coding_exam_100", 130), ("coding_exam_110", 157), ("coding_exam_100", 157))
CODING_LATER = (("coding_100", 130), *((f"coding_{first}", 157) for first in ("110", "100", "090", "080", "060")))
CODING_BEFORE = tuple((f"coding_{first}", c) for first, cs in ((100, (60, 90, 100)), (110, (60, 100, 110))) for c in cs)
FIRST_LATER = (("tests1_100", 140), *((f"tests1_{first}", 400) for first in (100, 110, 120, 130)))
SECOND_LATER = tuple((f"tests2_{first}", 390) for first in (140, 150, 160, 170))
FIRST_BEFORE, SECOND_BEFORE = (("tests1_110", 110), ("tests1_120", 120), ("tests1_130", 100)), (("tests2_150", 150), ("tests2_170", 170))
ABANDONED = (("tests2_abandoned", 170), ("tests2_abandoned", 390))
LEFT_OUT = (("tests2_left_out_140", 150), ("tests2_left_out_160", 170))
DROPPED = (("repair30_recent_dropped", 120), ("repair30_recent_dropped", 130), ("repair30_older_dropped", 130))

# file and checkpoint | updates in between | pairs | lift | plain change, as Tables 22 and 23 print them
TRAINED = """coding_100 110 | 1-10 | 1,131 | 99.7% (99-100) | 99.6% (99-100)
coding_110 120 | 1-10 | 695 | 99.3% (99-100) | 98.7% (97-100)
coding_100 130 | 21-30 | 1,131 | 100.0% (100-100) | 99.6% (99-100)
coding_110 157 | 38-47 | 695 | 95.8% (93-99) | 94.7% (91-98)
coding_100 157 | 48-57 | 1,131 | 97.8% (95-99) | 94.9% (92-97)
coding_090 157 | 58-67 | 1,775 | 95.2% (93-97) | 93.8% (91-96)
coding_080 157 | 68-77 | 1,997 | 96.4% (95-98) | 90.0% (87-92)
coding_060 157 | 88-97 | 609 | 87.0% (79-93) | 84.1% (77-90)
tests1_100 110 | 1-10 | 2,206 | 89.5% (86-93) | 89.1% (87-92)
tests1_110 120 | 1-10 | 1,439 | 85.8% (81-90) | 89.3% (85-93)
tests1_100 140 | 31-40 | 2,206 | 82.5% (79-86) | 81.7% (79-84)
tests1_130 400 | 261-270 | 275 | 80.4% (71-90) | 88.4% (79-94)
tests1_120 400 | 271-280 | 620 | 77.4% (68-85) | 80.3% (75-86)
tests1_110 400 | 281-290 | 1,439 | 84.3% (80-88) | 89.2% (85-93)
tests1_100 400 | 291-300 | 2,206 | 88.4% (86-91) | 82.1% (80-85)
tests2_140 150 | 1-10 | 1,900 | 89.6% (86-93) | 90.1% (87-93)
tests2_160 170 | 1-10 | 1,298 | 80.3% (75-86) | 80.0% (75-85)
tests2_170 390 | 211-220 | 1,453 | 69.2% (65-74) | 61.2% (55-67)
tests2_160 390 | 221-230 | 1,298 | 71.6% (66-78) | 62.2% (56-68)
tests2_150 390 | 231-240 | 1,597 | 76.1% (72-80) | 65.2% (59-71)
tests2_140 390 | 241-250 | 1,900 | 87.8% (84-91) | 80.7% (77-84)
repair32_recent 179 | 24-80 | 60 | 100.0% (94-100) | 98.3% (91-100)
repair32_older 179 | 1,208-1,280 | 40 | 85.0% (71-93) | 62.5% (47-76)
repair30_recent_used 130 | 12-40 | 40 | 100.0% (91-100) | 100.0% (91-100)
repair30_older_used 130 | 212-240 | 40 | 82.5% (68-91) | 80.0% (65-90)
contest_A 0 | 1-10 | 25 | 84.0% (65-94) | 80.0% (61-91)
contest_B 0 | 1-10 | 37 | 94.6% (82-99) | 100.0% (91-100)"""
NEVER = """tests2_abandoned 170 | - | 1,127 | 52.7% (47-57) | 51.4% (46-56)
tests2_abandoned 390 | - | 1,127 | 49.2% (43-56) | 48.7% (43-54)
coding_exam_100 110 | 10 | 841 | 61.4% (54-68) | 66.3% (60-73)
coding_exam_110 120 | 10 | 500 | 54.2% (44-64) | 62.0% (53-72)
coding_exam_100 130 | 30 | 841 | 53.0% (46-60) | 66.5% (60-73)
coding_exam_110 157 | 47 | 500 | 45.8% (38-54) | 62.2% (55-69)
coding_exam_100 157 | 57 | 841 | 51.8% (45-59) | 65.3% (59-72)
repair30_recent_dropped 130 | 12-40 | 40 | 57.5% (42-71) | 57.5% (42-71)
repair30_older_dropped 130 | 212-240 | 40 | 50.0% (35-65) | 45.0% (31-60)"""
BEFORE = """coding_100 100 | 0-9 | 1,131 | 53.9% (48-60) | 48.0% (42-54)
coding_110 110 | 0-9 | 695 | 48.5% (39-58) | 44.9% (35-55)
coding_100 90 | 10-19 | 1,131 | 59.9% (53-67) | 53.7% (46-61)
coding_110 100 | 10-19 | 695 | 51.8% (41-62) | 50.6% (41-60)
coding_100 60 | 40-49 | 1,131 | 66.9% (61-74) | 50.6% (41-60)
coding_110 60 | 50-59 | 695 | 53.7% (45-63) | 51.9% (42-61)
tests1_110 110 | 0-9 | 1,439 | 49.5% (44-55) | 40.7% (35-46)
tests1_120 120 | 0-9 | 620 | 46.9% (40-55) | 37.6% (32-44)
tests1_130 100 | 30-39 | 275 | 62.9% (49-75) | 26.5% (17-40)
tests2_150 150 | 0-9 | 1,597 | 47.8% (42-54) | 44.4% (39-50)
tests2_170 170 | 0-9 | 1,453 | 49.1% (44-54) | 47.4% (43-52)
repair32_recent 169 | 0-56 | 60 | 55.0% (42-67) | 45.0% (33-58)
repair30_recent_used 120 | 0-28 | 40 | 35.0% (22-50) | 42.5% (29-58)
repair30_recent_dropped 120 | 0-28 | 40 | 60.0% (45-74) | 52.5% (37-67)"""


@lru_cache(None)
def file(name):
    return npz(HERE / "passes" / f"{name}.npz")


@lru_cache(None)
def read(name, checkpoint, instead=None):
    """All responses of one file, read by one checkpoint, as arrays with one number per response.
    r = probability of a token at the checkpoint / the one in the log. instead: a checkpoint (or the start model) in place of the log
    d            sum of log r, the plain change
    lift         sum of (r - 1) / root of the sum of (r - 1)^2, single r held at 100
    top, lowest  largest and smallest value that the log of the product r1 r2 ... rt takes on the way
    advantage    reward minus the mean of all logged responses to the prompt, those left out of training included"""
    z = file(name)
    change = z["change" if checkpoint == 0 else f"change_{checkpoint}"].astype(float)
    if instead is not None:
        change -= z[f"change_{instead}"]
    tokens = z["tokens"].astype(int)
    first = np.cumsum(tokens) - tokens
    r, so_far = np.exp(np.minimum(change, 50)), np.cumsum(change)
    held, free = np.minimum(r, CAP) - 1, r - 1
    of = lambda x: np.add.reduceat(x, first)
    out = SimpleNamespace(name=name, checkpoint=checkpoint, tokens=tokens, d=of(change), v=of(change**2), excess=of(held))
    out.lift, out.without_cap, out.capped = out.excess / np.sqrt(of(held**2)), of(free) / np.sqrt(of(free**2)), int((r > CAP).sum())
    out.top, out.lowest = (x.reduceat(so_far, first) - np.append(0, so_far)[first] for x in (np.maximum, np.minimum))
    step, row = z["step"].astype(int), z.get("row", np.arange(len(z["step"])))
    if name.startswith("contest"):  # one rewarded (0), one failed (1) and one cut-off answer (2) to every question
        prompt, reward = z["stretch"] * 1000.0 + z["text"], np.where(z["kind"] == 2, np.nan, z["kind"] == 0)
        step = step - z["stretch"].astype(int) - 9  # against the checkpoint after the ten steps
    else:
        prompt, reward = step * 1000 + z["prompt"], z["reward"] if "reward" in z else z["passed"]
    mean = {p: reward[prompt == p].mean() for p in np.unique(prompt)}
    out.step, out.prompt, out.reward = step[row], prompt[row], reward[row]
    out.advantage = out.reward - np.array([mean[p] for p in out.prompt])
    return out


def line(which, point=0.01):
    """the point below which 1% (or 99%) of the lifts lie, among responses that were written after the checkpoint"""
    return np.quantile(read(*which).lift, point)


def hardest(r):
    """at least a quarter as far from the mean of the prompt as the farthest response of the ten steps"""
    return np.abs(r.advantage) >= np.abs(r.advantage).max() / 4 - 1e-9


def pushed_down_hard(name, checkpoint):
    r = read(name, checkpoint)
    return r.lift[(r.advantage < 0) & hardest(r)]


def pairs(r, value="lift", keep=None, sign=1, reward=None):
    """[pairs in the right order, pairs] of every prompt; a tie counts one half. Prompts with equal rewards have no pair"""
    k = np.ones(len(r.prompt), bool) if keep is None else keep
    x, y, prompt, out = sign * getattr(r, value)[k], (r.reward if reward is None else reward)[k], r.prompt[k], []
    for p in np.unique(prompt):
        a, b = x[prompt == p], y[prompt == p]
        better, gap = b[:, None] > b + 1e-6, a[:, None] - a
        out.append((((gap > 0) + 0.5 * (gap == 0))[better].sum(), better.sum()))
    return np.array(out, float).reshape(-1, 2)


def share(*tables):
    return np.divide(*np.concatenate(tables).sum(0))


def next_ones(run):
    """a run at its next checkpoints"""
    return [read(*own) for own, _ in NEXT[run]]


def span(shares):
    return f"{100 * min(shares):.0f}% to {100 * max(shares):.0f}%"


def of(*tables):
    right, every = np.concatenate(tables).sum(0)
    return f"{count(right)} of {count(every)}"


def interval(x, seed=0, draws=2000):
    """95%: prompts drawn again; with one pair per prompt Wilson's interval"""
    if (x[:, 1] == 1).all():
        n, p, z = len(x), x[:, 0].mean(), 1.96
        middle, half = p + z * z / 2 / n, z * np.sqrt(p * (1 - p) / n + z * z / 4 / n / n)
        return (middle - half) / (1 + z * z / n), (middle + half) / (1 + z * z / n)
    s = x[np.random.default_rng(seed).integers(len(x), size=(draws, len(x)))].sum(1)
    return np.quantile(s[:, 0] / np.maximum(s[:, 1], 1), [0.025, 0.975])


def updates(r, before=False):
    """updates of the optimizer between the training on a response and the checkpoint, for every response"""
    many = UPDATES.get(r.name.split("_")[0], 1)
    more = many > 1 or r.name.startswith("contest")
    return (r.step - r.checkpoint - more if before else r.checkpoint - r.step + more) * many


def tables(say):
    """Tables 22 and 23, three lines for every row"""
    for table, short, rows, sign in (("22", "15", TRAINED, 1), ("23", "16", NEVER, 1), ("23", "16", BEFORE, -1)):
        for line in rows.splitlines():
            which, age, many, *printed = line.split(" | ")
            name, checkpoint = which.split()
            r = read(name, int(checkpoint))
            u = updates(r, sign < 0)
            here = "-" if "abandoned" in name else count(u.min()) + (f"-{count(u.max())}" if np.ptp(u) > 0 else "")
            row = name + (f" at {checkpoint}" if checkpoint != "0" else "") + (", written later" if sign < 0 else "")
            tell = lambda what, paper, here: say(f"Table {table}", f"{row}: {what}", paper, here, short=f"Table A.{short}")
            tell("updates, pairs", f"{age} | {many}", f"{here} | {count(pairs(r, sign=sign)[:, 1].sum())}")
            for value, what, cell in zip(("lift", "d"), ("lift", "plain change"), printed):
                x = pairs(r, value, sign=sign)
                low, high = interval(x)
                tell(what, cell, f"{percent(share(x))} ({100 * low:.0f}-{100 * high:.0f})")
