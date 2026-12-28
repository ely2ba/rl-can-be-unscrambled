"""A log claims that the reasoning was masked although it carried loss, or that a prompt was excluded although it was trained on:
from how many responses on does one notice? (Section 5.6)

From: data/lora_runs/false_masks.npz (drawn sets of responses in Coding-32B and Sales-27B), mask_totals.json (results of the two
Repair runs), data/lost_step/small_gaps.npz (texts behind every row of the input embedding that moved). checks/masks.py calls it.
The rest of Appendix F is counted in checks/lost_step_gaps.py."""

import numpy as np

from checks.base import DATA, npz, percent


def up(x):
    """rounded to a whole number, halves upwards"""
    return int(np.floor(x + 0.5))


def noticed(share):
    """a log claims that this part was masked in a set of responses, although it was trained (weight about 1). The same sets with
    a true claim would read 1 less. Alarm: above the value that one true claim in 100 passes"""
    ok = np.isfinite(share)  # in very small sets the reasoning can be impossible to read
    return np.mean(ok & (share > np.quantile(share[ok] - 1, 0.99)))


def enough(z, name):
    """smallest number of responses from which on a false claim is noticed in 95% of the drawn sets (interpolated)"""
    size, seen = [], []
    for key in sorted(k for k in z if k.startswith(name) and k[len(name) :].isdigit()):
        size.append(z[f"{key}|size"].mean())
        seen.append(noticed(z[key].astype(float)))
    k = max((i + 1 for i, p in enumerate(seen) if p < 0.95), default=0)
    return np.exp(np.interp(0.95, seen[k - 1 : k + 1], np.log(size[k - 1 : k + 1]))) if k else size[0]


def false_masks(say, stored):
    """by the way in which the responses are chosen: spread over the prompts, whole prompts, one repository (Repair-30B)"""
    z, repair, short = npz(DATA / "lora_runs" / "false_masks.npz"), [stored["Repair-30B"], stored["Repair-32B"]], dict(short="T.2")
    over = lambda x: "over 99%" if x > 0.99 else percent(x)
    here = over(min(noticed(z[f"{run}|{way}|1%"].astype(float)) for run in ("coding", "sales") for way in ("spread", "random")))
    say("5.6", "false claims about 1% of the responses noticed, two LoRA sets", "over 99%", here, **short)
    here = over(min(r["noticed_at_one_percent"][way] for r in repair for way in ("spread", "random")))
    say("5.6", "  the same, two Repair runs", "over 99%", here, summary=True, **short)
    need = [[enough(z, f"{run}|{way}|") for way in ("spread", "random")] for run in ("coding", "sales")]
    need += [[r["responses_noticed_in_95_percent"][way] for way in ("spread", "random")] for r in repair]
    every = [up(x) for x in sum(need, [repair[0]["responses_noticed_in_95_percent"]["real"]])]
    say("5.6", "responses that suffice for 95%, fewest and most", "16 to 81", f"{min(every)} to {max(every)}", summary=True, **short)
    trained = [z[f"{run}|trained_responses"] for run in ("coding", "sales")] + [r["trained_responses"] for r in repair]
    part = [n / total for some, total in zip(need, trained) for n in some]
    say("F", "  as a share of all responses", "0.3% to 0.5%", f"{percent(min(part))} to {percent(max(part))}", summary=True, **short)


def excluded(say):
    """one trained prompt that the log calls excluded is noticed if some row of the input embedding moved whose word stood in the
    texts of this prompt alone"""
    z, seen = npz(DATA / "lost_step" / "small_gaps.npz"), []
    for run in ("first", "second", "repair32b"):
        many, holder = z[f"{run}_view_many"].astype(int), z[f"{run}_prompt"][z[f"{run}_view_who"]]
        start = np.cumsum(many) - many
        first, last = np.minimum.reduceat(holder, start), np.maximum.reduceat(holder, start)
        trained = np.unique(z[f"{run}_prompt"][z[f"{run}_trained"]])
        seen.append(np.isin(trained, first[first == last]).mean())
    say(
        "5.6",
        "one trained prompt that the log calls excluded is noticed",
        "55% to 68%",
        f"{percent(min(seen), 0)} to {percent(max(seen), 0)}",
        short="T.1",
    )
