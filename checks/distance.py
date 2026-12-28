"""How far apart checkpoints may lie, what can be known beforehand, and what to keep.

From: data/distance (its README.md says what every array is) and experiments/forecast (the sealed forecast for Math-32B).
The forecast, Table 12 and the subtraction are in checks/distance_more.py."""

import numpy as np

from checks.base import DATA, count, js, npz, pairs, percent
from checks.distance_more import deceive, forecast, keep

TITLE = "Distance between checkpoints, a forecast, and what to keep"
PLACES = "Section 9, one paragraph of Section 10, Appendices A.5, B, L and M; short version: Section 7 and Appendices D.5, E, F, Q, U and V"
D = DATA / "distance"
# Table 21: responses between checkpoints; p: only the distance of the published checkpoints is known
SETTINGS = """PermitForge, Qwen3.8 27B: 30p | E2K game, Qwen3.8 27B: 32 | Apollo Research, OLMo 3.1 32B: 64 | exp14, Nemotron 49B: 64
Sales agent, Qwen3.8 27B: 128 | Hanabi, Qwen3 32B: 256 | UK AISI, OLMo 3.1 32B: 640 | Prompt optimization, Word Chain, 30B: 800
Five-model study, 27B and 120B: 1,098 | Chemistry, Qwen3.8 27B: 1,200p | Hewitt lab, length and judge, 120B: 1,280
Luna, Qwen3.8 27B: 1,280p | mr-runs, Qwen3.8 27B: 1,280p | Difficult advice, gpt-oss-120b: 2,560 | Hewitt lab, coding, 120B: 2,560
OpenThoughts-Agent, Qwen3 32B: 2,560 | ben072292, Qwen3.6 27B: 3,840 | PGCodeLLM, Qwen3 32B: 5,120
Prompt optimization, MMLU, 30B: 5,120 | ReasoningRegisters, OLMo 3 32B: 5,120 | ftajwar, Qwen3 30B-A3B: 5,120p
Snowball, 67B-A2B: 6,144p | rlmath, Qwen3 30B-A3B: 6,144p | Geodesic, OLMo 3 32B: 6,400 | Corin, Nemotron 3 120B: 7,680p
Oracle lens, first run, 27B: 10,240 | Prompt optimization, sycophancy, 30B: 10,240 | TMax 27B: 12,800p | harisarang, Gemma 31B: 12,800
Oracle lens, affine reward, 27B: 22,400 | Tulu 3 70B: 25,600 | OLMo 2 32B Instruct: 35,840 | Tulu 3 405B: 46,400
Olmo 3 and 3.1 32B Think: 51,200p | Oracle lens, five models, 27B to 2.8T: 51,200 | MAEM 27B: 245,760p
Activation explainer, 27B: 403,200p | MAEMM last-16, 27B: 819,200p"""


def share(reading, reward, prompt, where=True):
    """accuracy and number of pairs, over the responses that have a reading"""
    seen = np.isfinite(reading) & where
    right, total = pairs(reading[seen], reward[seen], prompt[seen])
    return right / total, total


def upper_end(reading, reward, prompt, draws=2000):
    """upper end of the 95% interval: prompts drawn again"""
    seen = np.flatnonzero(np.isfinite(reading))
    seen = seen[np.argsort(prompt[seen], kind="stable")]
    groups = np.split(seen, np.flatnonzero(np.diff(prompt[seen])) + 1)
    each = np.array([pairs(reading[g], reward[g], prompt[g]) for g in groups])
    dice = np.random.default_rng(0)
    return np.quantile([np.divide(*each[dice.integers(len(each), size=len(each))].sum(0)) for _ in range(draws)], 0.975)


def all_weights(say):
    """the first Repair-30B run, read from checkpoints 10 to 190 steps apart; a step has 512 responses"""
    z = npz(D / "repair30b.npz")
    step, prompt, reward, text = z["step"], z["step"].astype(int) * 64 + z["prompt"], z["reward"], z["text"]
    say("9.1", "Repair-30B: pairs that the text names rightly", "86.7%", percent(share(text, reward, prompt)[0]), short="V")
    far, seen = {}, np.isfinite(z["reading"])
    for apart in np.unique(z["steps_apart"]):
        columns = np.flatnonzero(z["steps_apart"] == apart)
        far[int(apart) * 512] = np.divide(
            *np.sum([pairs(z["reading"][q, c], reward[q], prompt[q]) for c in columns for q in [seen[:, c]]], 0)
        )
    for responses, printed, digits in ((5120, "93.6%", 1), (25600, "88%", 0), (51200, "82.7%", 1)):
        say("9.1", f"the weights, checkpoints {count(responses)} responses apart", printed, percent(far[responses], digits), short="V")
    last = max(k for k in far if far[k] > upper_end(text, reward, prompt))
    say("Fig. 30", "largest distance with the weights above the text's interval", "25,600", count(last), short="Fig. A.9")
    say("9.1", "responses between the checkpoints of steps 10 and 200", "97,280", count(max(far)))
    column, ahead = z["reading"][:, np.flatnonzero(z["steps_apart"] == 50)[0]], []
    for first in (10, 60, 110):
        own = (step > first) & (step <= first + 50) & np.isfinite(column)
        ahead.append("text" if share(text, reward, prompt, own)[0] > share(column, reward, prompt, own)[0] else "weights")
    say("9.1", "ahead in each stretch of 25,600 (first: lost step, restart)", "text weights weights", " ".join(ahead), short="V")
    full, one_bit = (share(z[k], reward, prompt) for k in ("released", "released_one_bit"))
    say("9.3", "released program: pairs", "42,008", count(full[1]), short="Q")
    say("9.3", "released program, full numbers", "95.7%", percent(full[0]), short="Q")
    say("9.3", "released program, one bit per row", "94.0%", percent(one_bit[0]), short="Q")
    in_steps = lambda a: (step > a) & (step <= a + 10)
    three = [share(z["recipe_counts"], reward, prompt, in_steps(a))[0] for a in (60, 120, 20)]
    say("B", "all tokens counted alike, three intervals", "72% 76% 78%", " ".join(percent(x, 0) for x in three), short="E")
    whole = " ".join(percent(share(z[k], reward, prompt)[0]) for k in ("recipe", "recipe_counts"))
    say("9.3", "with probabilities; all tokens counted alike, whole run", "95.7% 76.5%", whole, short="Q")


def lora(say, fixed):
    """Coding-32B has a checkpoint after every step, so any distance can be tried: five windows of steps in each of the two runs"""
    z = npz(D / "coding32b.npz")
    high, right = [], {}
    for run in (3, 4):
        q, own = z["text_run"] == run, z["far_run"] == run
        high.append(upper_end(z["text_guess"][q], z["text_reward"][q], z["text_prompt"][q]))
        for column, apart in enumerate(z["steps_apart"]):
            readings = z["far_reading"][own, column].T
            if np.isfinite(readings).any():  # the second run is too short for the largest distance
                seen = [np.isfinite(r) for r in readings]
                total = np.sum([pairs(r[q], z["far_reward"][own][q], z["far_prompt"][own][q]) for r, q in zip(readings, seen)], 0)
                right.setdefault(int(apart) * 64, []).append(total[0] / total[1])
    far = {apart: np.mean(r) for apart, r in right.items() if len(r) == 2}
    say("Fig. 30", "Coding-32B, 64 responses apart, mean of two runs", "98%", percent(far[64], 0), short="Fig. A.9")
    say("C", "640 and 1,280 responses apart", "93.1%, 88.5%", f"{percent(far[640])}, {percent(far[1280])}", short="F")
    first = fixed["only_the_result_was_kept"]["coding_32b_run_3_first_reading"]
    say("C", "the first reading of one run", "90.4%, 86.6%", ", ".join(map(percent, first.values())), summary=True, short="F")
    last = max(k for k in far if far[k] > np.mean(high))
    say("Fig. 30", "largest distance with the weights above the text's interval", "1,280", count(last), short="Fig. A.9")
    prompt = z["near_step"].astype(int) * 100 + z["near_prompt"]
    for what, k, printed in (("with probabilities", "near_reading", "98%"), ("all tokens counted alike", "near_reading_counts", "95%")):
        say("9.3", f"Coding-32B, every step, {what}", printed, percent(share(z[k], z["near_reward"], prompt)[0], 0), short="Q")


def published(say):
    """a setting used for several models counts once"""
    rows = {}
    for r in js(D / "spacing.json"):
        rows.setdefault(r["setting"], []).append(r)
    between = {k: np.mean(list({r["responses_between_own"] or r["responses_between_public"] for r in v})) for k, v in rows.items()}
    say("9.1", "published settings, groups", "38, 26", f"{len(rows)}, {len({r['group'] for v in rows.values() for r in v})}", short="V")
    x = np.array(list(between.values()))
    say("9.1", "median distance", "5,120", count(np.median(x)), short="V")
    say("M", "half of the settings lie between", "1,220, 12,800", ", ".join(count(q) for q in np.quantile(x, [0.25, 0.75])), short="V")
    of = lambda kind, most=np.inf: sum(v[0]["trained"] == kind and between[k] <= most for k, v in rows.items())
    whole, some = (of("all weights", 25600), of("all weights")), (of("LoRA", 128), of("LoRA"))
    say("9.1", "all weights trained: at most 25,600 responses apart", "7 of 12", "{} of {}".format(*whole), short="V")
    say("9.1", "LoRA: at most 128 responses apart", "4 of 23", "{} of {}".format(*some), short="V")
    say("Fig. 31", "settings that save often enough", "11 of 35", f"{whole[0] + some[0]} of {whole[1] + some[1]}")
    say("Fig. 31", "settings that do not say what is trained", "3", count(of("not stated")))
    no_length = sum(all(r["responses_whole_run"] is None for r in v) for v in rows.values())
    say("Fig. 31", "settings that do not state the length of the run", "4", count(no_length))
    for name, printed in (x.rsplit(": ", 1) for line in SETTINGS.splitlines() for x in line.split(" | ")):
        public = "p" * (rows[name][0]["responses_between_own"] is None)
        say("Table 21", name, printed, count(np.rint(between[name])) + public, short="Table A.24")


def two_checkpoints(say, fixed):
    """what the first and the last checkpoint of a run still show"""
    z = npz(D / "repair30b_two_checkpoints.npz")
    limit = []
    for program, printed in (("first", "26"), ("second", "30")):
        weight, error, reward = (z[f"{k}_{program}"] for k in ("weight", "error", "reward"))
        # the error that the fit reports is too small; the scatter of tokens that nobody rewarded says by how much
        clear = reward[0] / reward[1] / (weight / error).std()
        say("9.1", f"standard errors of the reward, {program} implementation", printed, f"{clear:.0f}")
        line = np.quantile(np.abs(weight), 0.99)  # one false alarm in 100, and found in nine of ten
        limit.append(line + (np.quantile(weight, 0.9) - np.quantile(weight, 0.1)) / 2)
    say("A.5", "limits of these two readings, in solved tasks", "0.11 to 0.14", " to ".join(f"{x:.2f}" for x in sorted(limit)), short="D.5")
    judged, rounds = js(D / "judged49b.json")["penalized"], fixed["judged_49b"]
    say("9.1", "Judged-49B: updates between the two checkpoints", "86", count(rounds["rounds"] * rounds["updates_per_round"]))
    outside = all(judged[k]["high"] < 0 for k in ("first", "second"))
    say("9.1", "both programs: a penalty (interval below zero)", "yes", "yes" if outside else "no", summary=True)
    factor = [judged["true_penalty"] / judged[k]["penalty"] for k in ("first", "second")]
    say("9.1", "both programs: its size within a factor of", "2", f"{np.ceil(max(max(f, 1 / f) for f in factor)):.0f}", summary=True)
    runs = js(D / "contest27b.json")["runs"]
    right = sum(max(r["z"]) >= 3 and int(np.argmax(r["z"])) == r["true_rule"] for r in runs)
    say("9.1", "Contest-27B: right one of four rules", "39 of 48", f"{right} of {len(runs)}")
    say("9.1", "by guessing", "12", count(len(runs) / 4))
    updates = [5120 / r["responses_per_step"] * r["updates_per_step"] for r in fixed["updates"]]
    say("9.1", "updates in 5,120 responses, runs of Section 7", "20 to 80", f"{min(updates):.0f} to {max(updates):.0f}")


def known_beforehand(say):
    """limit = constant x ratio / z; the constant comes from two groups of runs, the test from all others"""
    points = {}  # in Contest-27B a point is the median over the runs of a series
    for p in js(D / "limits.json"):
        key = (p["runs"], p["fixed_the_constant"], p["series"], p["steps_apart"], p["changes"] if p["runs"] != "Contest-27B" else 0)
        points.setdefault(key, []).append(p["limit"] * p["z"] / p["ratio"])
    fit = [np.median([x for k, v in points.items() if k[0] == runs and k[1] for x in v]) for runs in ("Coding-32B", "Repair-30B")]
    five = np.sqrt(np.prod(fit))
    say("A.5", "constant of the formula", "5", f"{five:.0f}", short="D.5")
    off = np.array([abs(np.log(np.median(v) / five)) for k, v in points.items() if not k[1]])
    say("9.2", "limits measured in other runs", "60", count(len(off)), short="D.5")
    say("9.2", "within a factor of 1.3 of the formula", "85%", percent((off < np.log(1.3)).mean(), 0), short="D.5")
    half, near = (1 / np.sqrt(1 - r**2) for r in (0.5, 0.9))
    wider = f"{half:.2f}, {near:.1f}"
    say("A.5", "factor on the limit if property and reward correlate at 0.5, 0.9", "1.15, 2.3", wider, short="D.5")


def run(say, raw=False):
    fixed = js(D / "settings.json")
    all_weights(say)
    lora(say, fixed)
    published(say)
    two_checkpoints(say, fixed)
    known_beforehand(say)
    forecast(say)
    keep(say, fixed)
    deceive(say)
