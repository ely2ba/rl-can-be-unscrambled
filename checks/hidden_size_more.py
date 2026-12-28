"""Part of hidden_size.py, called by it: audits of correct logs with real groups of prompts (Appendix J).

From data/hidden_size: readings_<run>.npz (one row per response) and real_groups.npz (the loudest value of every single audit,
made from the readings by programs/hidden_size/real_groups.py). With --raw the audits of Sales-27B are made anew from the
readings."""

import importlib.util

import numpy as np

from checks.base import DATA, EXPERIMENTS, ROOT, count, js, npz, percent

FOLDER = DATA / "hidden_size"
PAPER, FIXED = 0, 1  # last axis: the audit of Section 6.3; the same after the correction for length
three = lambda shares, digits=1: ", ".join(percent(v, 0 if v in (0, 1) else digits) for v in shares)


def line_of(untouched):
    """alarm line: one correct log in 100 lies above it"""
    return np.quantile(np.asarray(untouched, float), 0.99, axis=0)


def reached(share, found, goal=0.9):
    """the share at which nine of ten audits find the reward: first passage, straight between neighbors on a log scale"""
    if found[0] >= goal:
        return share[0]
    for a, b, low, high in zip(share, share[1:], found, found[1:]):
        if low < goal <= high:
            return float(np.exp(np.log(a) + (goal - low) / (high - low) * np.log(b / a)))
    return np.inf


class Readings:
    """every response of a run: its reading in rewards and its logged reward, both minus the mean of the prompt"""

    def __init__(self, name):
        self.z = npz(FOLDER / f"readings_{name}.npz")
        self.prompt, self.length = self.z["prompt"].astype(int), self.z["length"].astype(float)
        self.logged = self.centre(self.z["logged"])
        self.reading = self.scaled(self.z["reading"])

    def centre(self, v):
        n = np.bincount(self.prompt)
        return v - (np.bincount(self.prompt, np.asarray(v, float)) / n)[self.prompt]

    def scaled(self, v):
        """in rewards: the error of the reading has no projection on the logged rewards"""
        v = self.centre(v)
        return v * (self.logged @ self.logged) / (v @ self.logged)

    def gain(self, v):
        """how much of a logged reward arrives in v, for the ten classes of response length"""
        edges = np.quantile(self.length, np.linspace(0, 1, 11))
        tenth = np.clip(np.searchsorted(edges, self.length, "right") - 1, 0, 9)
        return np.bincount(tenth, v * self.logged) / np.bincount(tenth, self.logged**2)

    def has(self):
        return np.unpackbits(self.z["has"], axis=1, count=len(self.z["words"]))


def accused(r, key, line=None):
    """share of the audits that accuse the correct log, for groups of 1%, 1.5% and 3% of the prompts"""
    return np.array([(r[f"{key}/{s}/real"] > line_of(r[f"{line or key}/{s}/random"])).mean(0) for s in range(3)])


def real_groups(say, raw):
    r = npz(FOLDER / "real_groups.npz")
    for name, key, before, after, digits in (
        ("Repair-32B, repositories", "repair32b/1", "12.8%, 26.5%, 59.8%", "3.0%, 2.2%, 1.5%", 1),
        ("Repair-30B, repositories", "repair30b/1", "0.5%, 2.5%, 2.2%", "0.5%, 1.8%, 1.0%", 1),
        ("Sales-27B, scenarios", "sales/1", "0.2%, 0.8%, 0.5%", "0.8%, 2.2%, 0.5%", 1),
        ("Contest-27B, single tasks", "contest/1", "100%, 100%, 100%", "18%, 100%, 100%", 0),
    ):
        share = accused(r, key)
        say("Table 18", f"correct logs accused: {name}", before, three(share[:, PAPER], digits), short="Table A.18")
        say("Table 18", f"after the correction: {name}", after, three(share[:, FIXED], digits), short="Table A.18")
    worst = np.max([accused(r, f"{run}/{k}") for run in ("coding_two", "coding_five") for k in (1, 2)], axis=(0, 1))
    here = "; ".join(f"up to {percent(v)}" for v in worst)
    say("Table 18", "Coding-32B, types of problem", "up to 2.5%; up to 2.0%", here, short="Table A.18")
    exam = EXPERIMENTS / "exam_result"
    label, kind = js(exam / "audit_label.json"), js(exam / "audit_problem.json")
    for what, d, before, after in (
        ("data sources", label, "3.2%, 3.5%, 100%", "1.5%, 0.8%, 0%"),
        ("kinds of tasks", kind, "3.0%, 3.5%, 100%", "2.5%, 1.2%, 1.5%"),
    ):
        say("Table 18", f"Mixed-120B, {what}", before, mixed(d, "P"), summary=True, short="Table A.18")
        say("Table 18", f"after the correction: Mixed-120B, {what}", after, mixed(d, "F"), summary=True, short="Table A.18")
    first, contest = accused(r, "repair32b/1"), accused(r, "contest/1")[:, FIXED]
    another = accused(r, "repair32b/another", line="repair32b/1")[:, FIXED]
    most = lambda v, digits: f"at most {percent(np.max(v), digits)}"
    here = f"up to {percent(another.max())}"
    say("Table 18", "another draw of the groups, Repair-32B, corrected", "up to 3.5%", here, short="Table A.18")
    say("6.3", "correct log of Repair-32B accused, up to", "60%", percent(first[:, PAPER].max(), 0), short="7, I.1")
    say("10", "the same after the correction", "3% or less", f"{percent(first[:, FIXED].max(), 0)} or less")
    quiet = [accused(r, f"{run}/1") for run in ("repair30b", "sales")]
    say("10", "Repair-30B, Sales-27B and Coding-32B", "at most 2.5%", most([worst[PAPER], *(q[:, PAPER].max() for q in quiet)], 1))
    fixed = [worst[FIXED], first[:, FIXED].max(), another.max(), *(q[:, FIXED].max() for q in quiet)]
    say("Table 1", "after the correction, all runs but Contest-27B", "at most 4%", most(fixed, 0), short="7")
    text = "every time" if contest.min() == 1 else f"{percent(contest.min(), 0)} to {percent(contest.max(), 0)}"
    say("Table 1", "after the correction, Contest-27B", "18% to 100%", text, short="7")
    causes(say, r)
    after_the_correction(say, r)
    beforehand(say, r)
    if raw:
        again(say, r)


def mixed(d, kind):
    return three([d[kind][share]["real"]["alarms"] for share in ("0.01", "0.015", "0.03")])


def causes(say, r):
    """the false alarms of Repair-32B: what they name, and why the reading is wrong there"""
    q, here = Readings("repair32b"), lambda what, paper, value: say("J", what, paper, value, short="O")
    repository, named = list(q.z["group1_names"]).index("numpy"), []
    for s in range(3):
        loud = r[f"repair32b/1/{s}/real"][:, PAPER] > line_of(r[f"repair32b/1/{s}/random"])[PAPER]
        named += list(r[f"repair32b/1/{s}/whose"][loud, PAPER, 0] == repository)
    text = "nearly every" if np.mean(named) > 0.95 else f"{sum(named)} of {len(named)}"
    here("alarms of Repair-32B that name the repository numpy", "nearly every", text)
    marks = q.z["marks"][q.prompt].astype(float)  # what the trainer's own files say about all eight responses to a prompt
    own = marks[np.arange(len(marks)), q.z["place"]]
    used = own - (marks.sum(1) - own) / 7  # its rule: minus the mean of the other seven
    same = (q.z["logged"] == own) & (np.abs(q.z["used"] - used) < 1e-6)
    here("responses whose logged and trained rewards agree", "25,709 of 25,709", f"{count(same.sum())} of {count(len(same))}")
    for what, v, paper in (("read", q.reading, "0.60 1.21"), ("foretold from the log alone", q.scaled(q.z["expected"]), "0.71 1.13")):
        gain = q.gain(v)
        here(f"share of a reward {what}: shortest, longest tenth", paper, f"{gain[0]:.2f} {gain[-1]:.2f}")
    quarter = npz(FOLDER / "other.npz")["movement"].reshape(4, -1).mean(1)
    here("the rows move in the last quarter, times the first", "1.6", f"{quarter[-1] / quarter[0]:.1f}")


def after_the_correction(say, r):
    found = []
    for name in ("repair32b", "repair30b", "sales"):  # half a reward in 1% of the prompts
        line = line_of(r[f"{name}/1/0/random"])
        there, elsewhere = r[f"{name}/1/0/hidden_there"][:, :, 1], r[f"{name}/1/0/hidden_elsewhere"]
        found.append(((there > line) & (there > elsewhere)).mean(0))
    say("J", "half a reward in 1% of the prompts found, corrected", "84%, 91%, 88%", three([f[FIXED] for f in found], 0), short="O")
    say("J", "the same without the correction", "83%, 88%, 82%", three([f[PAPER] for f in found], 0), short="O")
    whole = r["contest/1/whole"] > line_of(r["contest/1/whole_random"])
    text = f"{whole[:, FIXED].sum()} of {len(whole)}; {whole[:, PAPER].sum()}"
    say("J", "Contest-27B, tasks above the line: corrected; before", "2 of 76; 3", text, short="7, O")
    chosen = accused(r, "coding_five/on_purpose", line="coding_five/1")[-1, FIXED]
    say("J", "Coding-32B, groups in which short responses earn more", "34%", percent(chosen, 0), short="O")


def beforehand(say, r):
    """without any truth: the log goes through the reader's equations, and the result is audited like a reading"""

    def alarms(name, label=None):
        """how many of the audits raise an alarm (for this label), by size of the groups"""
        loud = [r[f"{name}/dry/{s}/real"] > line_of(r[f"{name}/dry/{s}/random"]) for s in range(3)]
        return np.array([(v & (label is None or r[f"{name}/dry/{s}/whose"][:, 0] == label)).sum() for s, v in enumerate(loud)])

    here, each = lambda what, paper, value, short="O": say("J", what, paper, value, short=short), len(r["sales/dry/0/real"])
    repository = list(npz(FOLDER / "readings_repair32b.npz")["group1_names"]).index("numpy")
    share = 100 * alarms("repair32b", repository) / each
    here("the log alone warns of numpy, Repair-32B", "2% to 9%", f"{share.min():.0f}% to {share.max():.0f}%")
    none = alarms("sales").sum()
    here("the log alone warns, Sales-27B", "in 1 of 1,200", f"in {none} of {count(3 * each)}" if none else "in none")
    share = 100 * max(alarms("coding_two").max(), alarms("coding_five").max()) / each
    here("the log alone warns, Coding-32B", "at most 4%", f"at most {share:.0f}%")
    always = alarms("contest").min() == len(r["contest/dry/0/real"])
    here("the log alone warns, Contest-27B", "every time", "every time" if always else "not always", short="7, O")
    other = npz(FOLDER / "other.npz")  # the test of Section 6.4 in its first form: alarm above three standard errors
    share = [(other[f"harmless/{name}"] > 3).mean() for name in ("repair32b", "repair30b_1", "repair30b_2")]
    here("harmless words accused: Repair-32B, both Repair-30B runs", "15.1%, 0.8%, 0.5%", three(share))


def again(say, r):
    """--raw: the audits of Sales-27B once more from the readings, with the program that made the file"""
    spec = importlib.util.spec_from_file_location("real_groups", ROOT / "programs" / "hidden_size" / "real_groups.py")
    program = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(program)
    out = {}
    program.audit_run(program.Run("sales"), out, "sales/1")
    same = all(np.allclose(out[k], r[k], atol=1e-3) for k in out if k.endswith(("real", "random", "hidden_there")))
    say("raw", "Sales-27B: loudest values of all audits, made anew", "the same", "the same" if same else "different")
