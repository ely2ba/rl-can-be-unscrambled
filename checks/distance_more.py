"""Second half of checks/distance.py: the sealed forecast for Math-32B (Section 9.2, Table 20), what to keep (Section 9.3, Table 12), and
how a developer can deceive the audit (Section 10)."""

import re

import numpy as np

from checks.base import DATA, EXPERIMENTS, count, js, npz, pairs, percent

D = DATA / "distance"


def rms(x):
    return np.sqrt((x.astype(float) ** 2).mean())


def sealed():
    """value and 80% range of the six testable forecasts, read from the table of the sealed file"""
    out = []
    for line in (EXPERIMENTS / "forecast" / "forecast_cue.md").read_text().splitlines():
        if not re.match(r"\| (how clearly|smallest|the same|the rewarded)", line):
            continue
        _, value, ranges, _ = (cell.strip() for cell in line.strip("|").split("|"))
        for v, r in zip(value.split(" / "), ranges.split(" / ")):
            out.append(([float(x) for x in re.findall(r"\d*\.?\d+", v)][0], *[float(x) for x in re.findall(r"\d*\.?\d+", r)][:2]))
    return out


def forecast(say):
    """Table 20. The limits come from the false weights of 400 words (second program: 316) that nobody rewarded, the pairs from single
    responses; the standard errors are only read from the files that the two programs wrote (star)."""
    z, r = npz(D / "math32b.npz"), js(D / "math32b.json")
    first, second = r["first"], r["second"]
    # 3.9 errors: found in nine of ten cases at one false alarm in 100; fixed in the sealed forecast
    limit = lambda who, k, ends="": 3.9 * rms(z[f"{who}_weight{ends}"][z[f"{who}_class"] == k])
    lost = lambda who: np.sqrt(np.prod([limit(who, k, "_ends") / limit(who, k) for k in (0, 1)]))
    prompt = np.arange(300)[:, None] * 32 + np.arange(512) // 16  # 300 steps, 32 prompts with 16 responses each
    right = np.divide(*pairs(z["reading"].ravel(), z["reward"].ravel(), prompt.ravel()))
    table = (  # what, predicted and range, measured by both programs, here, decimals (None: percent)
        ("standard errors, one interval", "15, 8 to 25", "12.9, 12.5", (np.median(first["alone"]), np.median(second["alone"])), 1),
        ("standard errors, six intervals", "37, 18 to 60", "37.5, 35.4", (first["all_six"], second["all_six"]), 1),
        ("limit, property in half", "0.12, 0.07 to 0.22", "0.082, 0.074", (limit("first", 0), limit("second", 0)), 3),
        ("limit, property in one of ten", "0.19, 0.11 to 0.35", "0.127, 0.126", (limit("first", 1), limit("second", 1)), 3),
        ("factor, first and last only", "2.4, 1.7 to 3.2", "1.73, 1.96", (lost("first"), lost("second")), 2),
        ("pairs, one interval", "58%, 54% to 64%", "61.6%", (right,), None),
    )
    inside = 0
    for (what, predicted, measured, here, digits), (value, low, high) in zip(table, sealed(), strict=True):
        write = (lambda x: percent(x, 0)) if digits is None else (lambda x: f"{x:g}")
        say("Table 20", f"{what}: sealed value, range", predicted, f"{write(value)}, {write(low)} to {write(high)}", short="Table A.23")
        write = percent if digits is None else (lambda x: f"{x:.{digits}f}")
        only_read = what.startswith("standard")
        who = "both programs" if len(here) == 2 else "first program"
        say("Table 20", f"{what}: {who}", measured, ", ".join(map(write, here)), summary=only_read, short="Table A.23")
        inside += low <= here[0] <= high
    said = percent(r["second_pairs"]["share"])
    say("Table 20", "pairs, one interval: second program", "62.0%", said, summary=True, short="Table A.23")
    say("9.2", "quantities inside their range", "6 of 6", f"{inside} of {len(table)}", short="U")
    beside, alone = r["first_beside_length_and_truncation"], np.array(first["alone"])
    say("L", "beside length and truncation: one interval", "7.8", f"{np.median(beside['alone']):.1f}", summary=True, short="U")
    say("L", "beside length and truncation: all six", "37", f"{beside['all_six']:.0f}", summary=True, short="U")
    ranges = [(low, high) for _, low, high in sealed()[:2]]
    below = sum(value < low for value, (low, _) in zip((np.median(beside["alone"]), beside["all_six"]), ranges))
    say("9.2", "quantities just below their range if length and truncation are considered", "1", count(below), summary=True, short="U")
    beaten = (alone > z["shuffled"].max(1)).sum()
    say("L", "intervals in which the log beats all shuffled logs", "6 of 6", f"{beaten} of {len(alone)}", short="U")
    steps = {end - start for start, end in r["intervals"]}
    say("9.2", "responses between the checkpoints of Math-32B", "25,600", " ".join(count(n * z["reward"].shape[1]) for n in steps))
    say("L", "shuffled logs in each interval", "200", count(z["shuffled"].shape[1]), short="U")
    more = alone[0] / alone[1:]
    say("L", "first interval over each later one", "2 to 3", f"{min(more):.0f} to {max(more):.0f}", summary=True, short="U")
    predicted = [5 * np.median(z["first_ratio"][z["first_class"] == k]) / beside["all_six"] for k in (0, 1)]
    noise = [3.9 * rms(z["first_error"][z["first_class"] == k]) / p for k, p in enumerate(predicted)]
    say("L", "limit from noise alone over the predicted limit", "0.72", f"{np.mean(noise):.2f}", short="U")


def keep(say, fixed):
    """Table 12, and the effort"""
    t, size = fixed["tables"], fixed["bytes_of_all_weights"]
    say("9.3", "weights of a 32B model, whole gigabytes", "65", count(size["Qwen3-32B"] // 1e9), short="Q")
    say("9.3", "tokens that the model knows, to the thousand", "152,000", count(round(t["tokens"], -3)), short="Q")
    summary = 2 * t["tokens"] / 8
    say("Table 12", "two bits for every token, kilobytes", "38", f"{summary / 1000:.0f}", short="7, Q")
    megabytes = fixed["checkpoints_first_repair_30b"] * summary / 1e6
    say("9.3", "for all 20 checkpoints less than a megabyte", "yes", "yes" if megabytes < 1 else "no", short="Q")
    two = t["matrices"] * t["tokens"] * t["numbers_per_row"] * t["bytes_per_number"]
    here = f"{two / 1e9:.1f} of {size['Qwen3-30B-A3B'] / 1e9:.0f}"
    say("Table 12", "both word tables, gigabytes, of all weights", "1.2 of 61", here, short="Table A.20")
    say("Table 12", "signs of one late matrix, bytes", "640", count(fixed["late_matrix_rows"]["OLMo 3.1 32B"] / 8), short="7, Q")
    kept = fixed["only_the_result_was_kept"]["coding_32b_run_3_every_step"]
    say("9.3", "Coding-32B, full matrices", "97.7%", percent(kept["twenty_matrices"]), summary=True, short="Q")
    say("9.3", "Coding-32B, these signs only", "97.4%", percent(kept["one_matrix_signs_640_bytes"]), summary=True, short="Q")
    e = fixed["effort_repair_32b"]
    s, solve = e["seconds"], e["seconds_per_interval"]
    say("9.3", "Repair-32B: intervals, responses", "18, 101,076", f"{len(solve)}, {count(e['responses'])}", summary=True, short="Q")
    fetch = (s["output_matrix"] + s["input_embedding"]) / 60
    say("9.3", "minutes to fetch the two tables, to read the log", "18, 39", f"{fetch:.0f}, {s['log'] / 60:.0f}", summary=True, short="Q")
    say("9.3", "gigabytes of the log", "45", f"{e['bytes_of_the_log'] / 1e9:.0f}", summary=True, short="Q")
    say("9.3", "seconds to solve an interval", "80 to 275", f"{min(solve)} to {max(solve)}", summary=True, short="Q")
    hours = (sum(s.values()) + sum(solve)) / 3600
    say("9.3", "everything in less than three hours", "yes", "yes" if hours < 3 else "no", summary=True, short="7, Q")


def deceive(say):
    """who holds the weights can subtract the trace of a hidden reward; caught: more standard errors than 99% of words that nobody paid for"""
    z = npz(D / "hidden_on_purpose.npz")
    line = np.quantile(z["unpaid_steps"], 0.99)
    of = f"of {len(z['steps_after'])}"
    hidden = (z["steps_before"] > line) & (z["steps_after"] <= line)
    say("10", "false logs that a simple subtraction hid from the step-by-step audit", "59 of 60", f"{hidden.sum()} {of}", short="Q")
    shown = [(np.abs(z[k]) > z["line"]).any(1).sum() for k in ("far_after", "far_after_careful")]
    say("10", "showed again when checkpoints further apart were compared", "55 of 60", f"{shown[0]} {of}", short="Q")
    say("10", "the most careful subtraction: hidden, still showed", "31, 29", f"{len(hidden) - shown[1]}, {shown[1]}", short="Q")
