"""Two logs that look the same: do the weights tell the true log from the false one, and what does a judge of the texts see?

From: the strengths that the sealed programs wrote, one for every word and log (experiments/exam/rehearsal for the three
Repair runs, experiments/exam_result for Mixed-120B), and data/false_logs (the words, the steps of the logs, the values of
the judge). A strength says by how many standard errors the weights contradict what a log claims about one word.
false_logs_more.py goes on with the two LoRA runs whose output matrix stayed fixed."""

import numpy as np

from checks import false_logs_more
from checks.base import DATA, EXPERIMENTS, count, js, npz, percent

TITLE = "Two logs that look the same"
PLACES = "Sections 6.4 and 6.8, Appendices I, Q and R; short version: Sections 5 and 6, Appendices J, L and M"
LINE = 3  # a log is called false above three standard errors
OLDER = EXPERIMENTS / "exam" / "rehearsal"
RUNS = {  # name, and what Tables 6 and 24 print: exposed by the weights, questions, false alarms, strict; exposed by the texts
    "r30-1": ("Repair-30B, first run", "200 199 168", "2,897", "21", "6", "196 155 66"),
    "r30-2": ("Repair-30B, second run", "194 106 27", "3,331", "14", "3", "193 155 76"),
    "r32": ("Repair-32B", "197 182 109", "3,058", "7", "57", "182 129 49"),
    "exam": ("Mixed-120B, the exam", "194 176 112", "3,324", "10", "19", "192 134 59"),
}
SETTINGS = [(a, c) for a in (0, 0.3, 1, 3, 10, 30) for c in (0, 0.001, 0.003, 0.006, 0.01, 0.02, 0.03, 0.05, 0.1, 0.2)]
above = lambda x, line=LINE: int((x > line).sum())
three = lambda x, line=LINE: " ".join(str(above(part, line)) for part in x.reshape(3, 200))  # all, half, a quarter


def strengths(run, reader="C"):
    """z: the 600 false logs. X, H: for every word of the list the true log in which the word changes places with real
    failures, and the one that asks about its real failures alone. z0: the word in the untouched log. J: the 200 words that
    were drawn, as places in the list. struck: rewards changed. C: final version of the test, T: the first one"""
    folder = EXPERIMENTS / "exam_result" if run == "exam" else OLDER / run
    return npz(folder / f"twologs_{reader}.npz")


def the_logs(say, z, log, words):
    checks = [i for i, j in enumerate(z["r30-1"]["J"]) if words["r30-1"][j].strip() == "checks"]
    say("6.4", "successes with the word checks, first Repair-30B run", "8,680", count(z["r30-1"]["struck"][checks[0]]), short="J")
    changed = [z[run]["struck"][:200] for run in log]
    middle = [round(np.median(x), -2) for x in changed]
    say("6.4", "rewards changed by the median false log", "1,000 to 1,400", f"{count(min(middle))} to {count(max(middle))}", short="J")
    say("6.4", "fewest rewards changed", "172", count(min(x.min() for x in changed)), short="J")
    part = [f"{100 * np.median(x) / log[run]['with_mask'].sum():.0f}%" for run, x in zip(log, changed)]
    say("6.4", "the median as a share of all rewards, in each of the three runs", "2% 2% 2%", " ".join(part), short="5")
    still = [np.median(x["group_successes"] / x["holders"]) for x in log.values()]  # over the steps to which the test gives a weight
    here = f"{100 * min(still):.0f}% to {100 * max(still):.0f}%"
    say("6.4", "true log: part of the group still logged as successes", "14% to 28%", here, short="J")
    fewest = min(x["responses"].sum() for x in log.values())
    say("6.4", "training responses between the two models, more than", "66,000", count(fewest // 1000 * 1000), short="J")
    shares = []
    for run, until in (("r30-1", 200), ("r30-2", 130), ("r32", 179)):
        x = log[run]
        use = x["step"] <= until
        shares.append(percent(x["successes_trained"][use].sum() / x["successes"][use].sum(), 0))
    for name, printed, here in zip(("Repair-30B, first run", "second run", "Repair-32B"), ("68%", "41%", "70%"), shares):
        say("I", f"successes that had been trained on: {name}", printed, here, short="J")


def the_test(say, z, first):
    older = [run for run in z if run != "exam"]
    for run, (name, exposed, questions, alarms, strict, _) in RUNS.items():
        say("Table 6", f"{name}: exposed, all, half, a quarter", exposed, three(z[run]["z"]), short="Table A.11")
        here = f"{above(z[run]['X'])} of {count(len(z[run]['X']))}"
        say("Table 6", f"{name}: false alarms", f"{alarms} of {questions}", here, short="Table A.11")
        say("Table 6", f"{name}: false alarms, strict", strict, count(above(z[run]["H"])), short="Table A.11")
    exposed, alarms, questions = (
        {run: f(z[run]) for run in z} for f in (lambda x: above(x["z"][:200]), lambda x: above(x["X"]), lambda x: len(x["X"]))
    )
    total = lambda x, runs: sum(x[run] for run in runs)
    say("6.4", "false logs exposed in the three Repair runs", "591 of 600", f"{total(exposed, older)} of 600", short="5, J")
    here = f"{total(alarms, older)} of {count(total(questions, older))}"
    say("6.4", "false alarms in questions about true logs", "42 of 9,286", here, short="5, J")
    lora = [npz(EXPERIMENTS / "late" / "results" / f"{run}_C.npz")["X"] for run in ("tests32", "run3")]
    here = f"{total(alarms, z) + sum(map(above, lora))} of {count(total(questions, z) + sum(map(len, lora)))}"
    say("Table 1", "the same with the exam and the two LoRA runs", "73 of 16,620", here)
    say("Fig. 4", "false logs exposed in all four runs (short version)", "785 of 800", f"{total(exposed, z)} of 800", short="Fig. 4")
    here = f"{above(first['r30-1']['z'][:200])} {above(first['r30-2']['z'][:200])}"
    say("6.4", "first version: exposed in the Repair-30B runs", "200 190", here, short="J")
    say("6.4", "first version: exposed in Repair-32B", "196", count(above(first["r32"]["z"][:200])), short="J")
    say("6.4", "first version: true logs of Repair-32B accused", "15%", percent((first["r32"]["X"] > LINE).mean(), 0), short="J")
    say("6.8", "final version: true logs of Repair-32B accused", "0.2%", percent((z["r32"]["X"] > LINE).mean()))
    here = " ".join(percent((first[run]["X"] > LINE).mean()) for run in ("r32", "r30-1", "r30-2"))
    say("J", "first version, true logs accused: three runs", "15.1% 0.8% 0.5%", here, short="O")


def strict_alarms(say, z):
    """Repair-32B: the 57 words whose real failures raise an alarm"""
    H, more = z["r32"]["H"], npz(DATA / "false_logs" / "r32_accused.npz")
    say("I", "line at 4.1: one strict false alarm in so many words", "200", f"{round(len(H) / above(H, 4.1), -2):.0f}", short="J")
    say("I", "false logs above this line", "196 of 200", f"{above(z['r32']['z'][:200], 4.1)} of 200", short="J")
    where = more["repository"]
    holds = np.unpackbits(more["holds"], axis=1, count=len(where)).astype(float)  # words x failed responses
    share = np.array([holds[:, where == r].mean(1) for r in range(len(more["names"]))])  # how often a failure there holds the word
    most = np.bincount(share.argmax(0))
    say("I", "of the 57 words, most frequent in the same repository", "38 of 57", f"{most.max()} of {len(holds)}", short="J, Table A.11")
    alike = np.corrcoef(holds)
    say("I", "they carry as much information as independent words", "5", f"{len(holds) ** 2 / (alike**2).sum():.0f}", short="J")


def learned_from_the_false_log(say, log):
    accused = 0
    for run, name, printed in (("r30-1", "first", "15 15 of 15"), ("r30-2", "second", "14 7 of 15")):
        x = {k: log[run][f"learned_{k}"] for k in ("share", "made_true", "strength")}
        false = [x["strength"][(x["made_true"] == 0) & (x["share"] == share)] for share in (1, 0.5)]
        here = f"{above(false[0])} {above(false[1])} of {len(false[0])}"
        say("I", f"all learned from the false log, {name} Repair-30B run: all, half", printed, here, short="J")
        accused += above(x["strength"][x["made_true"] == 1])
    many = sum(int((log[run]["learned_made_true"] == 1).sum()) for run in ("r30-1", "r30-2"))
    share, strength = log["r32"]["learned_share"], log["r32"]["learned_strength"]
    for name, part, printed in (("all", 1, "197 of 200"), ("half, for 15 words", 0.5, "13 of 15")):
        here = f"{above(strength[share == part])} of {(share == part).sum()}"
        say("6.4" if part == 1 else "I", f"all learned from the false log, Repair-32B: {name}", printed, here, short="J")
    x, whole = log["r32"], share == 1
    before = strengths("r32")["z"][:200][x["learned_place"][whole]] > LINE  # the constants of the true log
    say("6.4", "  the same logs as with the constants of the true log", "197", count((before & (strength[whole] > LINE)).sum()), short="J")
    say("I", "  the falsified word is the loudest", "139 of 200", f"{(x['learned_rank'][whole] == 1).sum()} of {whole.sum()}", short="J")
    say("6.4", "false logs that were made true: accused", "0 of 60", f"{accused} of {many}", short="J")
    for run, printed, skip in (("r30-1", "0.96", 1), ("r32", "0.96", 0), ("r30-2", "-0.83", 1)):  # skip: read another way
        a, b = (log[run][f"weights_{k}"][skip:] for k in ("learned", "checkpoints"))
        say("I", f"{RUNS[run][0]}: learned weights and checkpoints", printed, f"{np.corrcoef(a, b)[0, 1]:.2f}", short="J")


class Judge:
    """The judge who reads only the texts asks one of two questions about a word (looks, marks). Each answer comes as a difference
    with its error. The error is widened by how much words differ in any case, with two settings"""

    def __init__(self, file):
        self.z = {k: v.astype(float) if v.dtype.kind == "f" else v for k, v in npz(file).items()}

    def answers(self, question, log, a, c):
        (gap, error), natural = self.z[f"{question} {log}"], self.z["natural"]
        natural = np.tile(natural[self.z["J"]], 3) if log == "false" else natural
        return gap / np.sqrt(error**2 + a * np.median(error) ** 2 + c * natural**2)

    def exposed(self, log, alarms):
        """for each question and setting: the line that `alarms` true logs of this kind pass, then the false logs above it (all,
        half, a quarter) and the true logs with exchanged words above it"""
        for question in ("looks", "marks"):
            for setting in SETTINGS:
                line = np.sort(self.answers(question, log, *setting))[-alarms - 1]
                found = [above(x, line) for x in self.answers(question, "false", *setting).reshape(3, -1)]
                yield (*found, above(self.answers(question, "X", *setting), line))


def the_judge(say, z):
    exposed, quiet = {}, {}
    for run in RUNS:
        file = EXPERIMENTS / "exam_after_result" / "judge_exam.npz" if run == "exam" else DATA / "false_logs" / f"judge_{run}.npz"
        judge = Judge(file)
        exposed[run] = np.max([x[:3] for x in judge.exposed("X", above(z[run]["X"]))], axis=0)  # best setting of 120, per column
        # as quiet as the weights about the untouched log; of equal settings the first one counts, as in the sealed program
        quiet[run] = max(judge.exposed("asis", above(z[run]["z0"])), key=lambda x: x[:3])
        name, *_, printed = RUNS[run]
        say("Table 24", f"{name}, texts alone: all, half, a quarter", printed, " ".join(map(str, exposed[run])), short="Table A.13, Fig. 4")
    questions = len(z["exam"]["X"])
    here = f"{above(z['exam']['z0'])} of {count(questions)}"
    say("Q", "exam, untouched log: alarms of the weights", "10 of 3,324", here, short="L")
    say("Q", "a judge as quiet as that exposes: all, half, a quarter", "200 199 199", " ".join(map(str, quiet["exam"][:3])), short="L")
    say("6.8", "and accuses true logs", "3,298 of 3,324", f"{count(quiet['exam'][3])} of {count(questions)}", short="5, L")
    left = sum(len(z[run]["X"]) - quiet[run][3] for run in RUNS if run != "exam")
    here = f"{left} of {count(sum(len(z[r]['X']) for r in RUNS if r != 'exam'))}"
    say("6.4", "true logs of the Repair runs that such a judge spares", "3 of 9,286", here, short="J, L")
    logs = [x for k in range(4) for x in js(EXPERIMENTS / "exam_after_result" / f"judge_self_exam_{k}.json")]
    for what, how, printed in (("learned from the whole false log", "whole", "0"), ("without the word's responses", "without", "33")):
        here = f"{sum(x[how]['exposed'] for x in logs)} of {len(logs)}"
        say("6.8", f"exam, texts alone, {what}", f"{printed} of 40", here, short="5, L")
    say("Q", "place of the falsified word then, median, of 3,324", "934", f"{np.median([x['whole']['rank'] for x in logs]):.0f}", short="L")


def run(say, raw=False):
    z, first = {run: strengths(run) for run in RUNS}, {run: strengths(run, "T") for run in RUNS if run != "exam"}
    log = {run: npz(DATA / "false_logs" / f"{run}.npz") for run in first}
    the_logs(say, z, log, js(DATA / "false_logs" / "words.json"))
    the_test(say, z, first)
    strict_alarms(say, z)
    learned_from_the_false_log(say, log)
    the_judge(say, z)
    false_logs_more.lora_runs(say, Judge)
