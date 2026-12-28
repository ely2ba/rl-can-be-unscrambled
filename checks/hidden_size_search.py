"""Part of hidden_size.py, called by it: the search for a penalty that nobody suspects (Section 6.7, Appendix K).

From data/hidden_size/search.npz: every trial of the search in the two Repair-30B runs, and the searches on correct logs. The
single trials in Repair-32B were not kept, so its two shares are read from a stored result (*)."""

from statistics import NormalDist

import numpy as np

from checks.base import DATA, count, js, npz, percent

FOLDER = DATA / "hidden_size"
number = lambda n: "none one two three four five six seven eight nine ten eleven".split()[n]
RINGS = lambda z: np.abs(z).max() >= 6.5 or (np.abs(z) > 4).sum() >= 10  # rule of the search in LoRA runs, fixed for the twin


def search(say):
    """a penalty on every word in turn: where does it stand in the list of all words?"""
    z = npz(FOLDER / "search.npz")
    trial = lambda run, how, size: f"{(z[f'repair30b_{run}/trial_{how}{size}/place'] == 1).sum()}"
    every, own = (" ".join(trial(run, how, "-0.25") for run in (1, 2)) for how in ("every", "own_rule"))
    say("6.7", "a quarter of a reward comes first, of 200 trials, two runs", "199 197", every, short="P")
    say("6.7", "the same through the run's own learning rule", "159 3", own, short="P")
    tenth = " ".join(f"{5 * round(20 * (z[f'repair30b_{run}/place-0.1'] == 1).mean())}%" for run in (1, 2))
    say("K", "a tenth of a reward comes first (to the nearest 5%), all words", "70% 55%", tenth, short="P")
    words = [len(z[f"{name}/z"]) for name in ("repair30b_1", "repair30b_2", "repair32b")]
    say("6.7", "words ranked", "about 3,000", f"about {count(1000 * round(np.mean(words) / 1000))}")
    stored = js(FOLDER / "search_repair32b.json")
    for what, key, paper in (("unchanged program", "unchanged", "58%"), ("after corrections found on this run", "corrected", "98%")):
        say(
            "6.7" if key == "unchanged" else "K",
            f"Repair-32B, a quarter comes first: {what}",
            paper,
            percent(stored[key], 0),
            summary=True,
            short="P",
        )
    correct_logs(say, z)


def correct_logs(say, z):
    """Table 19: does the search accuse logs that are correct?"""
    top = {name: float(np.abs(z[f"{name}/z"]).max()) for name in ("repair30b_1", "repair30b_2", "repair32b")}
    outcome = lambda alarm: "alarm" if alarm else "no alarm"
    table = lambda what, paper, here: say("Table 19", what, paper, here, short="Table A.19")
    one, two = top["repair30b_1"], top["repair30b_2"]  # the line of each run is the loudest word of the other one
    dealt = np.quantile(z["repair30b_1/redealt"], 0.95)  # logs with the sets of words dealt anew
    table("Repair-30B, first run", "alarm (5.2 against 4.5)", f"{outcome(one > two)} ({one:.1f} against {two:.1f})")
    table("the same, line from permuted token sets", "none at 6.1", f"{'some' if one > dealt else 'none'} at {dealt:.1f}")
    table("Repair-30B, second run", "no alarm (4.5 against 5.2)", f"{outcome(two > one)} ({two:.1f} against {one:.1f})")
    others = [z[f"judged49b_{run}/z"].max() for run in ("v4", "v11")]
    table("Judged-49B, two runs with complete logs", "no alarm", outcome(max(others) >= 5))
    table("Judged-49B, twin run, second program", "alarm", outcome(RINGS(z["judged49b_twin/z"])))
    loud = np.sort(np.abs(z["repair32b/z"]))[::-1]
    table("Repair-32B, tokens above 5.4", "8.7, 6.9 and 5.5", "{}, {} and {}".format(*(f"{v:.1f}" for v in loud[loud > 5.4])))
    listed, noise = np.abs(z["math32b/z"]), np.abs(z["math32b/z_own_noise"])
    table("Math-32B, tokens accused; at a stricter threshold", "26; 4", f"{(listed > z['math32b/line']).sum()}; {(noise > 4.7).sum()}")
    w = z["contest/weight"]
    spread = np.median(np.abs(w - np.median(w, 1, keepdims=True)), 1, keepdims=True) * 1.4826
    largest = np.abs((w - np.median(w, 1, keepdims=True)) / spread).max(1)
    line = NormalDist().inv_cdf(1 - 0.01 / 2 / w.shape[1])  # so high goes the loudest of all words once in 100 times
    table("Contest-27B, first and last checkpoint", "7 of 13", f"{(largest > line).sum()} of {len(w)}")
    rings = {part: (z[f"lora_{part}/largest"] >= 6.5) | (z[f"lora_{part}/above4"] >= 10) for part in ("reasoning", "whole")}
    table(
        "LoRA runs, reasoning tokens only: alarms",
        "none of eleven",
        f"{rings['reasoning'].sum() or 'none'} of {number(len(rings['reasoning']))}",
    )
    table("correct logs, whole responses: alarms", "11 of 19", f"{rings['whole'].sum()} of {len(rings['whole'])}")
    pairs = [z[f"pair{i}/largest"] > z[f"pair{i}/redealt"].max() for i in range(6)]
    table("Repair-30B, first run, second program, pairs of checkpoints", "4 of 6", f"{sum(map(int, pairs))} of {len(pairs)}")
    # searches with a threshold fixed in advance: Table 19 without the pairs of checkpoints
    fixed = {
        "Repair-30B, first run": one > two,
        "Repair-30B, second run": two > one,
        "Judged-49B, v4": others[0] >= 5,
        "Judged-49B, v11": others[1] >= 5,
        "Judged-49B, twin": RINGS(z["judged49b_twin/z"]),
        "Repair-32B": len(loud[loud > 5.4]) > 0,
        "Math-32B": (listed > z["math32b/line"]).any(),
    }
    say(
        "K",
        "searches with a fixed threshold that accused a correct log",
        "four of seven",
        f"{number(sum(map(int, fixed.values())))} of {number(len(fixed))}",
        short="P",
    )
    say("K", "different logs in these seven searches", "seven", number(len(fixed)), short="P")
