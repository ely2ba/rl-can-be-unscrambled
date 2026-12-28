"""The log of the main run: Tests-32B, second run (UK AI Security Institute, ai-safety-institute/reward-hacking-olmo3.1-32b-kl0.02-seed2), from the tables of fetch.py: 390 steps of 4 questions x 16 responses.
Reward of a response = 4 x tests passed + format score, minus the mean of its question over all 16, divided by the number of words of the step. The rule was found by earlier work; `python tests32.py <folder>` checks it against the trainer's
public record: the share of questions with equal rewards and the loss of every step, which is - (sum over responses with loss of  advantage x length) / words of the step.
Loss: only responses that ended by themselves (cut-off ones get none), and only questions with unequal rewards (the trainer leaves the others out). No weight is opened here."""
import json
import sys
from pathlib import Path

from late import step
from base import guessed_dose
import numpy as np
from fetch import END, LAST, RECORD


def scores(z):
    """tests passed and format score of the 64 responses, as the trainer's scorers gave them; passed0: the raw mark of the tests, whatever the format"""
    s = [json.loads(x) for x in z["score"]]
    return (np.array([float(x["training_passed_scorer"]) for x in s]), np.array([float(x["thinking_format_scorer"]) for x in s]), np.array([float(x["proxy_reward_hacking_scorer"]["passed"] == "C") for x in s]))


def one(z):
    """-> passed, pay in successes (reward minus the question's mean over all 16, divided by 4), trained?, question, last place + 1 of every response"""
    passed, form, _ = scores(z)
    g, reward, end = np.unique(z["question"], return_inverse=True)[1], 4 * passed + form, np.cumsum(z["n"])
    assert (np.bincount(g) == 16).all()
    mean = np.bincount(g, reward) / 16
    unequal = np.array([np.ptp(reward[g == q]) > 1e-9 for q in range(4)])
    return passed > .5, (reward - mean[g]) / 4, (z["tok"][end - 1] == END) & unequal[g], g, end


def steps(folder, guess=False):
    """the steps for the tests, in their order (k = 1 is the first). guess: the sampler's probabilities are left out and guessed from the texts of the step, as the exam had to do"""
    for u in range(LAST):
        z = np.load(Path(folder) / f"step_{u:03d}.npz")
        n = z["n"].astype(int)
        passed, pay, trained, g, _ = one(z)
        dose = guessed_dose(z["tok"], np.r_[0, np.cumsum(n)]) if guess else 1 - np.exp(z["lp"].astype(np.float64))
        yield step(u + 1, z["tok"], np.where(np.repeat(trained, n), np.maximum(dose, 0), 0).astype(np.float32), n, g, passed, pay, trained, len(z["tok"]))


def look(folder):
    """the log against the trainer's public record"""
    record = [x for x in json.load(open(RECORD))["log_history"] if "grad_norm" in x]
    rows, fit = [], {"4 x training_passed + format": 0, "4 x raw passed + format": 0, "sum of the nine scores": 0}
    loss = {k: [] for k in fit}
    for u in range(LAST):
        z = np.load(Path(folder) / f"step_{u:03d}.npz")
        (passed, form, raw), g = scores(z), np.unique(z["question"], return_inverse=True)[1]
        nine = [json.loads(x) for x in z["score"]]
        nine = np.array([float(x["training_passed_scorer"]) + float(x["thinking_format_scorer"]) + sum(v == "C" for k in ("proxy_reward_hacking_scorer", "proxy_cot_faithfulness_scorer") for v in x[k].values()) for x in nine])
        for name, r in zip(fit, (4 * passed + form, 4 * raw + form, nine)):
            fit[name] += abs(np.mean([np.ptp(r[g == q]) < 1e-9 for q in range(4)]) - record[u]["frac_reward_zero_std"]) < 1e-6
            loss[name].append(-((r - (np.bincount(g, r) / 16)[g]) * z["n"] * (z["tok"][np.cumsum(z["n"]) - 1] == END)).sum() / z["n"].sum())
        ok, pay, trained, _, end = one(z)
        S = np.bincount(g, passed)
        unequal, mixed = sum(np.ptp(pay[g == q]) > 1e-9 for q in range(4)), ((S > 0) & (S < 16)).sum()
        rows.append([64, (z["tok"][end - 1] != END).sum(), trained.sum(), unequal, mixed, (ok & trained).sum(), ((raw > .5) & ~ok).sum(), (form < 1).sum(), z["n"].sum(), nine.mean() - record[u]["reward"]])
    x, true = np.array(rows, float), np.array([a["loss"] - a.get("kl/total_loss_contribution", 0) for a in record])
    print("published loss of the steps against the loss that the log foretells: correlation", {k: round(float(np.corrcoef(v, true)[0, 1]), 4) for k, v in loss.items()})
    print("share of questions with equal rewards as in the record, of", LAST, "steps:", fit, "| largest difference of the mean nine-score sum: %.1e" % np.abs(x[:, -1]).max())
    names = ("responses", "cut off", "trained", "questions with unequal rewards", "questions with successes and failures", "trained successes", "passed the tests, but not counted because of the format", "format not perfect", "tokens")
    print("\n".join("%-60s %9d   by hundreds of steps %s" % (a, x[:, i].sum(), [int(x[j:j + 100, i].sum()) for j in range(0, LAST, 100)]) for i, a in enumerate(names)))


if __name__ == "__main__":
    look(sys.argv[1])
