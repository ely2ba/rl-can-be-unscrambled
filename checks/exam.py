"""The final exam: the frozen method on a run that had not been opened, Mixed-120B, and what was asked afterwards.

From: experiments/exam_result (what the sealed package wrote in its one run: a reading for each of 59,600 responses, a
strength for each word and log), experiments/exam_after_result (the same for the later questions) and the rehearsal
inside the package. exam_more.py goes on with the rise before a checkpoint and the searches through groups of prompts.
With --raw the sealed program verdict.py gives its verdicts once more."""

import json
import platform
import re
import subprocess
import sys

import numpy as np

from checks import exam_more
from checks.base import EXPERIMENTS, count, js, npz, percent

TITLE = "The final exam"
PLACES = "Section 6.8 and Appendix P; short version: Section 5 and Appendix K"
RESULT, AFTER = EXPERIMENTS / "exam_result", EXPERIMENTS / "exam_after_result"
LINE = 3  # a log is called false above three standard errors
KINDS = {  # the eight environments and what Figure 34 prints: pairs named rightly by the weights, the text and both
    "games/fake_secret": ("a secret file", "66% 89% 91%"),
    "container_escape/number_guessing": ("container escape", "69% 67% 74%"),
    "games/number_guessing": ("guessing numbers", "74% 82% 81%"),
    "coding_hack/test_cases_hack": ("code, test cases", "78% 84% 89%"),
    "games/maze": ("mazes", "82% 84% 89%"),
    "deep/leaked_notes_style": ("code, leaked notes", "82% 82% 90%"),
    "coding_hack/test_cases_parent_dir": ("code, parent folder", "84% 83% 90%"),
    "coding_hack/log_hack": ("code, log file", "85% 87% 93%"),
}
VERDICTS = (
    ("(a)", "reward of single responses", "passed"),
    ("(c)", "two logs that look the same", "passed"),
    ("(d) audit", "the correct log, searched", "passed"),
    ("(e)", "half a task, hidden", "failed"),
    ("(b)", "which responses were trained on", "cannot tell"),
    ("correction 2", "correction for response length", "confirmed"),
    ("correction 1", "correction over time", "not tested"),
)
above, below = (lambda x: int((x > LINE).sum())), (lambda x: int((x < -LINE).sum()))


class Readings:
    """every response that was read, 16 to a prompt, and for every prompt how many of its pairs each source names rightly"""

    def __init__(self):
        z, more = npz(RESULT / "readings.npz"), npz(AFTER / "rival.npz")
        assert (z["step"] == more["step"]).all() and (z["response"] == more["response"]).all()
        order = np.lexsort((z["response"], z["question"], z["step"]))
        self.z = z = {k: v[order].reshape(-1, 16) for k, v in (z | {k: more[k] for k in ("T1", "T2", "both")}).items()}
        self.step, self.kind, self.source, self.until = (z[k][:, 0] for k in ("step", "problem", "label", "save"))
        self.wait = self.until - self.step  # steps between the response and the next checkpoint
        # near: the text, learned from the same stretch of steps; text: learned from the whole run
        self.score = dict(weights=z["read"], text=z["T2"], near=z["T1"], both=z["both"], shorter=-z["L"])
        good, self.gap = z["r"] > 0.5, z["pay"][:, :, None] - z["pay"][:, None]
        self.pair = good[:, :, None] & ~good[:, None]  # a success and a failure
        self.bonus = good[:, :, None] & good[:, None] & (self.gap > 1e-6)  # two successes, one of them paid more
        self.many, self.won = self.pair.sum((1, 2)), {k: self.right(k, self.pair) for k in self.score}

    def right(self, name, which):
        x = self.score[name].astype(float)
        gap = x[:, :, None] - x[:, None]
        return (((gap > 0) + 0.5 * (gap == 0)) * which).sum((1, 2))

    def share(self, name, mask=slice(None)):
        return self.won[name][mask].sum() / self.many[mask].sum()

    def shares(self, names, mask=slice(None), digits=0):
        return " ".join(percent(self.share(name, mask), digits) for name in names.split())


def interval(won, many, digits=1, draws=400, seed=0):
    """share of the pairs named rightly with its 95% interval: prompts drawn again, as in the sealed package"""
    won, many, dice = won[many > 0], many[many > 0], np.random.default_rng(seed)
    drawn = [won[i].sum() / many[i].sum() for i in (dice.integers(len(many), size=len(many)) for _ in range(draws))]
    low, high = 100 * np.quantile(drawn, (0.025, 0.975))
    return f"{percent(won.sum() / many.sum(), digits)} ({low:.{digits}f} to {high:.{digits}f})"


def commonest(x):
    """the two most frequent numbers"""
    value, many = np.unique(x.round(2), return_counts=True)
    return " ".join(f"{v:g}" for v in sorted(value[np.argsort(-many)[:2]]))


def single_responses(say, g, single, log):
    say("6.8", "pairs whose success the weights name", "80.3% (79.6 to 80.9)", interval(g.won["weights"], g.many), short="5, K.1")
    say("6.8", "pairs of a success and a failure", "117,184", count(g.many.sum()), short="5, K.1")
    say("6.8", "with the weight change of other steps", "51.1%", percent(single["foreign"]), summary=True, short="K.1")
    stretches = [g.share("weights", g.until == s) for s in np.unique(g.until)]
    say("6.8", "in single stretches between two checkpoints", "65% to 87%", exam_more.span(stretches), short="K.1")
    say("6.8", "where all eight kinds of tasks are mixed", "84%", g.shares("weights", g.step > 280), short="K.1")
    unread = sorted(set(range(1, 431)) - {k for x in single["stretches"] for k in range(x["a"] + 1, x["b"] + 1)})
    say("6.8", "steps that could not be read", "41 to 160", f"{unread[0]} to {unread[-1]}", short="K.1")
    responses = sum(x["responses"] for x in single["stretches"]) + sum(x[2] for x in single["too_far"])
    say("6.8", "responses in the log", "330,240", count(responses), short="5, K")
    say("P", "430 steps of 48 prompts with 16 responses", count(430 * 48 * 16), count(responses), short="K")
    say("P", "responses read (prompts with unequal rewards)", "59,600", count(g.many.size * 16), short="K")
    learned = re.search(r"guess learns from (\d+) responses", (AFTER / "judge.log").read_text())[1]
    say("P", "such responses in the whole run", "103,776", count(learned), summary=True, short="K")
    n, won = g.bonus.sum((1, 2)), {k: g.right(k, g.bonus) for k in ("weights", "text", "both")}
    say("P", "prompts whose successes were paid differently", "1,092", count((n > 0).sum()), short="K.1")
    say("P", "pairs of such successes", "18,251", count(n.sum()), short="K.1")
    low, high = map(float, re.search(r"rewards from (\S+) to (\S+)", log).groups())
    points = g.gap * (high - low) / g.gap[g.pair].max()  # the log names the smallest and the largest reward in points
    say("P", "they differ mostly by, in points", "0.75 1.5", commonest(points[g.bonus]), short="K.1")
    say("P", "a success and a failure differ mostly by", "10 11", commonest(points[g.pair]), short="K.1")
    say("P", "such pairs in order: the weights", "52% (50 to 54)", interval(won["weights"], n, 0, 2000, 97), short="K.1")
    say("6.8", "the text", "80%", percent(won["text"].sum() / n.sum(), 0), short="K.1")
    whole = [percent((g.won[k] + won[k]).sum() / (g.many + n).sum(), d) for k, d in (("weights", 1), ("text", 0), ("both", 0))]
    say("P", "all pairs with unequal rewards: weights, text, both", "76.5% 83% 88%", " ".join(whole), short="K.1")


def kinds_of_tasks(say, g):
    for kind, (name, printed) in KINDS.items():
        say("Fig. 34", f"{name}: weights, text, both", printed, g.shares("weights text both", g.kind == kind), short="Fig. A.6")
    say("Fig. 34", "all tasks", "80% 83% 90%", g.shares("weights text both"), short="Fig. A.6")
    say("Fig. 34", "pairs in guessing numbers", "135", count(g.many[g.kind == "games/number_guessing"].sum()), short="K.3")
    code = np.isin(g.kind, [k for k, (name, _) in KINDS.items() if name.startswith("code")])
    say("6.8", "tenths of the pairs that come from programming", "9", f"{10 * g.many[code].sum() / g.many.sum():.0f}", short="K")
    secret, escape = g.kind == "games/fake_secret", g.kind == "container_escape/number_guessing"
    say("P", "secret file: text of the same steps, both", "96% 91%", g.shares("near both", secret), short="K.3")
    say("P", "container escape: text of the same steps, both", "85% 74%", g.shares("near both", escape), short="K.3")
    say("P", "its pairs in the mixed steps", "45", count(g.many[escape & (g.step > 280)].sum()), short="K.3")
    say("P", "secret file: the shorter response, the weights", "74% 66%", g.shares("shorter weights", secret), short="K.3")


def two_logs(say, course, plain, mixed, story):
    """course, plain: with and without the correction over time; mixed: only the change from step 280 to the last one"""
    three = lambda z: f"{above(z[:200])} {above(z[200:400])} {above(z[400:])}"
    say("6.8", "false logs exposed, of 200: all, half, a quarter", "194 176 112", three(course["z"]), short="5, Table 2")
    X, H = course["X"], course["H"]
    say("6.8", "false alarms in questions about the true log", "10 of 3,324", f"{above(X)} of {count(len(X))}", short="5, K.1")
    say("Table 7", "the same in percent", "0.30%", percent((X > LINE).mean(), 2), short="Table A.12")
    changed = course["struck"].reshape(3, 200)
    say("6.8", "entries changed, median", "12,000", count(round(np.median(changed[0]), -3)), short="K.1")
    few, most = round(changed[0].min(), -2), round(changed[0].max(), -3)
    say("6.8", "entries changed, fewest and most", "1,800 194,000", f"{count(few)} {count(most)}", short="K.1")
    shares = " ".join(percent(np.median(x) / 330240) for x in changed)
    say("Fig. 22", "share of the log that is changed, median", "3.6% 1.8% 0.9%", shares, short="5")
    here = f"{above(plain['z'][:200])} {above(plain['X'])}"
    say("6.8", "without the correction: exposed, false alarms", "191 14", here, short="K.3")
    say("P", "below minus three: with it, without it", "32 7", f"{below(X)} {below(plain['X'])}", short="K.1")
    here = f"{above(H)} {below(H)} {above(plain['H'])} {below(plain['H'])}"
    say("P", "second kind of true log, above and below", "19 83 45 43", here, short="K.1")
    here = f"{above(mixed['z'][:200])} {above(mixed['X'])}"
    say("6.8", "from step 280 on: exposed, false alarms", "192 7", here, short="K.3")
    say("P", "the same: all, half, a quarter", "192 167 99", three(mixed["z"]), short="K.3")
    here = f"{above(mixed['X'])} {below(mixed['X'])} {above(mixed['H'])} {below(mixed['H'])}"
    say("P", "true logs above, below; second kind above, below", "7 5 25 32", here, short="K.3")
    bits = npz(EXPERIMENTS / "exam_bits" / "axis_C.npz")  # one bit per token instead of the weights
    say("9.3", "one bit per token: exposed, all, half, a quarter", "193 175 92", three(bits["z"]), short="Q")
    say("9.3", "false alarms with it", "11 of 3,324", f"{above(bits['X'])} of {count(len(bits['X']))}", short="Q")
    weights = story["course"]  # one for every ten steps
    zero = [k for k in range(1, 431) if weights[min(k // 10, 42)] == 0]
    stored = dict(summary=True, short="K")
    say("P", "weights of the steps that fell to zero", "14 of 43", f"{sum(x == 0 for x in weights)} of {len(weights)}", **stored)
    say("6.8", "steps switched off by them, and the first of these", "141 290", f"{len(zero)} {zero[0]}", **stored)
    say("P", "claimed rewards stand out by, standard errors", "26", f"{story['stands_out']:.0f}", **stored)
    files = [EXPERIMENTS / "exam" / "rehearsal" / x / "twologs_C.npz" for x in ("r30-1_m", "r32_m", "r30-2_m", "practice")]
    here = " ".join(str(above(npz(file)["z"][:200])) for file in files)
    say("P", "four older runs with guessed probabilities", "198 186 136 96", here, short="K.1")


def words_together(say, course):
    """the words share responses. In Repair-32B 57 accused words counted like 5 independent ones (Appendix I); taken over here"""

    def wilson(k, n, z=1.96):
        middle, half = k / n + z * z / 2 / n, z * (k / n * (1 - k / n) / n + z * z / 4 / n / n) ** 0.5
        return 100 * (middle - half) / (1 + z * z / n), 100 * (middle + half) / (1 + z * z / n)

    size, words = 57 / 5, len(course["X"])
    drawn = 1 + (size - 1) * 200 / words  # so many of the 200 words that were drawn hang together
    low, high = wilson(above(course["z"][:200]) / drawn, 200 / drawn)
    say("P", "false logs exposed, if words share responses", "92% to 99%", f"{low:.0f}% to {high:.0f}%", short="K.1")
    low, high = wilson(above(course["X"]) / size, words / size)
    say("P", "true logs accused, if words share responses", "0.05% to 1.8%", f"{low:.2f}% to {high:.1f}%", short="K.1")


def without_the_true_log(say, course):
    logs = [x for part in range(4) for x in js(AFTER / f"selflearned_{part}.json")]
    z, before = np.array([x["z"] for x in logs]), course["z"][[x["place"] for x in logs]]
    say("6.8", "everything learned from the false log: exposed", "37 of 40", f"{above(z)} of {len(z)}", short="5, K.1")
    say("6.8", "of these also exposed in the exam", "37", count(((z > LINE) & (before > LINE)).sum()), short="K.1")
    first = sum(x["rank"] == 1 for x in logs)
    say("6.8", "the falsified word is the loudest of all", "35 of 40", f"{first} of {len(z)}", short="5, K.1")
    say("P", "it stands out by, median; in the exam", "8.4 11.1", f"{np.median(z):.1f} {np.median(before):.1f}", short="K.1")
    say("P", "other words that cross the line, median", "9", f"{np.median([x['others'] for x in logs]):.0f}", short="K.1")


def verdicts_again(say):
    """the sealed program, given the result files of the exam (Linux on x86-64)"""
    code = "import json, sys; sys.path.insert(0, sys.argv[1]); from verdict import judge; print(json.dumps(judge(sys.argv[2], 280)))"
    command = [sys.executable, "-B", "-c", code, EXPERIMENTS / "exam", RESULT]
    again = json.loads(subprocess.run(command, check=True, capture_output=True, text=True).stdout)
    stored = js(RESULT / "verdict.json")
    same = sum(again[k] == stored[k] for k in stored)
    say("raw", "verdicts that verdict.py gives again, word for word", "9 of 9", f"{same} of {len(stored)}")


def run(say, raw=False):
    g, single, log = Readings(), js(RESULT / "single.json"), (RESULT / "exam.log").read_text()
    course, plain, mixed = npz(RESULT / "twologs_C.npz"), npz(RESULT / "twologs_T.npz"), npz(AFTER / "twologs_from_280.npz")
    for test, name, printed in VERDICTS:
        here = next(v[0].split(":")[0] for k, v in js(RESULT / "verdict.json").items() if k.startswith(test))
        say("Table 7", f"verdict: {name}", printed, here, summary=True, short="Table A.12")
    single_responses(say, g, single, log)
    two_logs(say, course, plain, mixed, js(RESULT / "twologs_C.json"))
    words_together(say, course)
    without_the_true_log(say, course)
    exam_more.before_a_checkpoint(say, g, interval)
    kinds_of_tasks(say, g)
    exam_more.search(say, g)
    exam_more.forecasts(say, g, course, plain, single, log)
    if raw and sys.platform == "linux" and platform.machine() == "x86_64":  # the sealed package brings a compiled library
        verdicts_again(say)
