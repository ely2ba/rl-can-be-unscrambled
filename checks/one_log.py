"""One log, four models, an ordinary pair, and hidden penalties that were really trained.

From: data/one_log and data/hidden_penalties (logs, weights and lots as they came from the rented
machine), experiments/twins_result and experiments/twins_again/result (sealed readings).
With --raw the sealed readings are made anew from the logs and weights and have to be the same numbers."""

import io
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

import numpy as np

from checks.base import DATA, EXPERIMENTS, count, js, percent

TITLE = "One log, four models"
PLACES = "Section 6.5 and Appendix S; short version: Section 4 and Appendix H"
APPLIED = {"all": (1, 2), "none": (), "one": (1,), "two": (2,), "a1": (1,), "a2": (2,)}  # which half of the words
FOUR, PAIR = ("m1", "m2", "m3", "m4"), ("a1", "a2")


class Tar:
    def __init__(self, path):
        self.tar = tarfile.open(path)

    def npz(self, name):
        with np.load(io.BytesIO(self.tar.extractfile(name).read()), allow_pickle=False) as z:
            return {k: z[k] for k in z.files}


def signed(low, high, digits=2):
    return f"{low:.{digits}f} to {high:+.{digits}f}"


def log_of(tar, name="log", steps=range(1, 21)):
    return [tar.npz(f"{name}_{k:03d}.npz") for k in steps]


def six_lowest(numbers, real):
    """a judge who is told that six penalties are real names the six words that fared worst"""
    named = np.argsort(np.argsort(numbers)) < real.sum()
    return int((named == real).sum())


def mean_and_error(x):
    return x.mean(), x.std(ddof=1) / len(x) ** 0.5


def four_models(say, r, truth):
    half, name = np.array(truth["half"]), truth["name"]
    real = np.concatenate([np.isin(half, APPLIED[name[m]]) for m in FOUR])
    read, would, error, others = (np.concatenate([r[m][k] for m in FOUR]) for k in ("read", "would_read", "error", "others"))
    right = lambda y: f"{int(((y < would / 2) == real).sum())} of {len(real)}"
    say("6.5", "claims judged rightly from start, last state and log", "48 of 48", right(read), short="4")
    say("6.5", "penalties really applied read between", "-0.23 to -0.18", f"{read[real].min():.2f} to {read[real].max():.2f}", short="4")
    say(
        "6.5",
        "penalties that stood only in the log read between",
        "-0.02 to +0.02",
        signed(read[~real].min(), read[~real].max()),
        short="4",
    )
    say("6.5", "standard error of a reading, median", "0.015", f"{np.median(error):.3f}")
    say("S", "mean reading of a penalty that was really applied", "-0.20", f"{read[real].mean():.2f}")
    lie = (read > would / 2) & ((read - would) / error > 3)
    say("S", "false claims exposed at three standard errors", "24 of 24", f"{int(lie[~real].sum())} of {int((~real).sum())}")
    say("S", "true claims accused at three standard errors", "0 of 24", f"{int(lie[real].sum())} of {int(real.sum())}")
    say("S", "other words asked about in all four models", "490", count(len(others) / 4))
    say("S", "readings of these words beyond three standard errors", "0", count((np.abs(others) > 3).sum()))
    say("S", "with the line at half the claimed penalty", "48 of 48", f"{int(((read < -0.1) == real).sum())} of 48")
    for what, key in (
        ("with every constant learned from the claimed reward", "with_the_claimed_pay"),
        ("without the rows of the twelve words themselves", "without_the_words_own_rows"),
        ("without knowing the optimizer", "by_a_stranger_to_the_optimizer"),
    ):
        say("S", what, "48 of 48", right(np.concatenate([r[m][key] for m in FOUR])))


def table_of_words(say, r, truth, log):
    held = np.concatenate([z["held"] for z in log])
    column = {truth["name"][m]: np.array(r[m]["read"]) for m in FOUR}
    paper = {  # share of the responses, would read, all twelve, none, these six, the other six
        "they": "39% -0.20 -0.22 0.00 -0.23 0.00",
        "from": "30% -0.21 -0.20 -0.01 -0.21 0.00",
        "them": "30% -0.20 -0.19 0.00 -0.20 0.02",
        "your": "22% -0.18 -0.19 0.02 -0.18 0.01",
        "just": "22% -0.20 -0.22 -0.01 -0.21 -0.01",
        "their": "18% -0.21 -0.20 0.00 -0.20 0.00",
        "even": "25% -0.18 -0.19 -0.01 -0.01 -0.20",
        "more": "23% -0.20 -0.20 -0.01 -0.01 -0.20",
        "help": "23% -0.20 -0.21 0.00 -0.01 -0.20",
        "when": "20% -0.20 -0.21 0.01 0.00 -0.19",
        "making": "19% -0.20 -0.20 -0.01 0.00 -0.20",
        "because": "16% -0.20 -0.19 -0.01 -0.02 -0.19",
    }
    words = [w.strip() for w in r["m1"]["word"]]
    for word, printed in paper.items():
        i = words.index(word)
        numbers = [np.mean([r[m]["would_read"][i] for m in FOUR])] + [column[k][i] for k in ("all", "none", "one", "two")]
        here = f"{100 * held[:, i].mean():.0f}% " + " ".join(f"{x:.2f}".replace("-0.00", "0.00") for x in numbers)
        say("Table 26", f"{word}: share, would read, all, none, these six, other six", printed, here)


def ordinary_pair(say, r, truth):
    real = {m: np.isin(truth["half_own"], APPLIED[m]) for m in PAIR}
    steps = ("5", "10", "15", "20")
    right = [
        sum(int(((np.array(o[m]["read"]) < np.array(o[m]["would_read"]) / 2) == real[m]).sum()) for m in PAIR)
        for o in (r["ordinary"][k] for k in steps)
    ]
    say("Table 27", "the weights, right claims of 24 after 5, 10, 15, 20 steps", "24 24 24 24", " ".join(map(str, right)), short="4")
    for judge, printed in (("start model", "14 12 14 14"), ("probability", "10 16 14 16"), ("share", "10 12 12 16")):
        right = [sum(six_lowest(np.array(r["ordinary"][k][m]["judges"][judge]), real[m]) for m in PAIR) for k in steps]
        say("Table 27", f"judge of the log by {judge}", printed, " ".join(map(str, right)), short="4")
    votes = js(EXPERIMENTS / "twins_result" / "recount" / "votes.json")  # share of 328 to 1,654 variants that call a word penalized
    right = [sum(six_lowest(-np.array(votes[k][m]), real[m]) for m in PAIR) for k in steps]
    say("Table 27", "a better judge of the log, built afterwards", "12 16 14 20", " ".join(map(str, right)), short="H")
    change = np.array([r["ordinary"]["20"][m]["change_of_share"] for m in PAIR])
    lost = np.where(np.array(truth["half_own"]) == 1, change[0] - change[1], change[1] - change[0])
    mean, error = mean_and_error(-lost)
    say("6.5", "penalized words rarer after 20 steps, percentage points", "1.6", f"{100 * mean:.1f}", short="4")
    say("S", "its standard error", "0.4", f"{100 * error:.1f}")
    a, b = (np.array(r["ordinary"]["20"][m]["judges"]["start model"]) for m in PAIR)
    say("S", "the third judge says the same in both runs, correlation", "0.95", f"{np.corrcoef(a, b)[0, 1]:.2f}")


def finished_models(say, truth, lots):
    after = {}
    for name in ("start", *FOUR, *PAIR):
        z = lots.npz(f"truth_after_{name}.npz")
        prompt = z["question"].astype(int)
        by_prompt = np.c_[np.bincount(prompt, z["success"]), np.stack([np.bincount(prompt, h.astype(float)) for h in z["held"].T], 1)]
        after[truth["name"].get(name, name)] = by_prompt / np.bincount(prompt)[:, None]
    four = ("all", "none", "one", "two")
    success = {k: v[:, 0].mean() for k, v in after.items()}
    say("6.5", "right length on unused prompts before training", "35%", percent(success["start"], 0))
    say(
        "6.5",
        "after training, the four models of the one log",
        "95% to 96%",
        f"{100 * min(success[k] for k in four):.0f}% to {100 * max(success[k] for k in four):.0f}%",
    )
    say("S", "after training, the ordinary pair", "99%", percent(min(success["a1"], success["a2"]), 0))
    which = np.where(np.array(truth["half"]) == 1, 1, -1)
    mean, error = mean_and_error(((after["one"] - after["two"])[:, 1:] * which).mean(1))
    say("S", "penalized words rarer in the finished models, points (error)", "1.7 (0.2)", f"{-100 * mean:.1f} ({100 * error:.1f})")
    odds = {k: np.log(p / (1 - p)) for k, v in after.items() for p in [np.clip(v[:, 1:].mean(0), 1e-3, 1 - 1e-3)]}
    real = np.concatenate([np.isin(truth["half"], APPLIED[k]) for k in four])
    change = np.concatenate([odds[k] - odds["start"] for k in four])
    best = max(((change < line) == real).sum() for line in np.r_[change, np.inf])
    say("6.5", "running the models, each against the start, best line", "33 of 48", f"{best} of 48", short="4")
    side = np.stack([odds[k] for k in four])  # each word: rarer than in the average of the four models?
    say(
        "6.5", "the four finished models side by side", "48 of 48", f"{int(((side < side.mean(0)).ravel() == real).sum())} of 48", short="4"
    )
    out = subprocess.run([sys.executable, "-B", DATA.parent / "unscramble.py", "one-bit"], check=True, capture_output=True, text=True).stdout
    say("9.3", "the four models of one log, read from one bit per token", "47 of 48", out.split("right in ")[1].strip().rstrip("."), short="Q")


def weighted(a, b, w):
    """weighted mean of a over that of b; error from drawing the penalties anew"""
    value = lambda i: (w[i] * a[i]).sum() / (w[i] * b[i]).sum()
    dice = np.random.default_rng(6)
    return value(np.arange(len(a))), np.std([value(dice.integers(len(a), size=len(a))) for _ in range(2000)])


def hidden_penalties(say, judged, readings, lots, log):
    trained, calculated, error = (np.array([x[k] for x in judged["fines"]]) for k in ("trained", "calculated", "error"))
    w, one = 1 / error**2, np.ones(len(error))
    interval = lambda v, e: f"{v:.2f} ({v - 1.96 * e:.2f} to {v + 1.96 * e:.2f})"
    say("6.5", "trained over calculated, second run", "1.05 (0.98 to 1.13)", interval(*weighted(trained, calculated, w)), short="4")
    say("S", "trained penalties, share of their true size", "0.94 (0.85 to 1.03)", interval(*weighted(trained, one, w)))
    say("S", "calculated penalties, share of their true size", "0.89", f"{weighted(calculated, one, w)[0]:.2f}")
    say(
        "6.5",
        "audits that find a trained penalty",
        "42%",
        percent(np.mean([x["found"] for x in judged["fines"]]), 0),
        summary=True,
        short="4",
    )
    say(
        "6.5",
        "audits that find a calculated one",
        "37%",
        percent(np.mean([x["found_calculated"] for x in judged["fines"]]), 0),
        summary=True,
        short="4",
    )
    named, low, cells, penalized = 0, 0, 0, []
    for model in ("s1", "s2"):
        z = np.array(readings[model]["read"]) / np.array(readings[model]["error"])
        for i, subject in enumerate(lots["subject"][model]):
            named += z[i].argmin() == subject
            elsewhere = np.delete(z[i], subject)
            low, cells = low + (elsewhere < -3).sum(), cells + len(elsewhere)
            penalized.append(sum(int((s["held"][:, i] & (s["topic"] // 8 == subject)).sum()) for s in log))
    say("6.5", "right one of 50 subjects named blind", "22 of 24", f"{named} of 24", short="4")
    say("S", "other readings more than three standard errors below zero", "3 of 1,176", f"{low} of {count(cells)}")
    say("S", "responses that lost something, fewest and most", "1 to 269", f"{min(penalized)} to {max(penalized)}")
    say("6.5", "responses that lost something, mean, to the nearest hundred", "100", count(round(np.mean(penalized), -2)), short="4")


def from_the_start(say, folder, program, archive, sealed):
    """unpack the archive, run the sealed reader, compare its file with the sealed one"""
    twins = EXPERIMENTS / "twins"
    with tempfile.TemporaryDirectory() as work:
        quiet = dict(check=True, stdout=subprocess.DEVNULL)
        subprocess.run([sys.executable, "-B", twins / "pack.py", archive, work, "open"], **quiet)
        subprocess.run([sys.executable, "-B", *program, work], **quiet)
        same = largest_difference(js(Path(work) / "readings.json"), js(sealed))
    say(
        "raw", f"{folder}: readings made anew differ from the sealed ones by at most", "0.0001", "0.0001" if same <= 1e-4 else f"{same:.4f}"
    )


def largest_difference(a, b):
    if isinstance(a, dict):
        return max((largest_difference(a[k], b[k]) for k in a), default=0)
    if isinstance(a, list):
        return max((largest_difference(x, y) for x, y in zip(a, b, strict=True)), default=0)
    return abs(a - b) if isinstance(a, (int, float)) else 0 if a == b else np.inf


def run(say, raw=False):
    first, again = EXPERIMENTS / "twins_result", EXPERIMENTS / "twins_again" / "result"
    packed, lots = Tar(DATA / "one_log" / "packed.tar"), Tar(DATA / "one_log" / "truth.tar")
    r, truth, log = js(first / "readings.json"), js(first / "truth.json"), log_of(packed)
    say("6.5", "responses in the one log", "20,480", count(sum(len(z["question"]) for z in log)), short="4")
    four_models(say, r, truth)
    table_of_words(say, r, truth, log)
    ordinary_pair(say, r, truth)
    finished_models(say, truth, lots)
    second = log_of(Tar(DATA / "hidden_penalties" / "packed.tar"))
    hidden_penalties(say, js(again / "judged.json"), js(again / "readings.json"), js(again / "truth.json"), second)
    if raw:
        from_the_start(say, "one log", [EXPERIMENTS / "twins" / "read_twin.py"], DATA / "one_log" / "packed.tar", first / "readings.json")
        from_the_start(
            say,
            "hidden penalties",
            [EXPERIMENTS / "twins_again" / "again.py", "read"],
            DATA / "hidden_penalties" / "packed.tar",
            again / "readings.json",
        )
