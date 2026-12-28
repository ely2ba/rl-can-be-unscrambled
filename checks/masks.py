"""Which tokens carried loss: the weight of each part of the text in the change of the weights.

From: data/lora_runs/mask_shares.npz (the least-squares equations of every step) and mask_totals.json; of the Repair runs only
results exist here. False claims about masks are in checks/masks_false.py, six recomputed steps in masks_steps.py, finished
models in masks_finished.py. The false claims about Coding-32B are drawn anew by `python check.py --raw lost_step`."""

from checks.base import DATA, js, npz
from checks.masks_false import excluded, false_masks
from checks.masks_finished import finished, pairs_of_models
from checks.masks_steps import again, coefficients, six_steps

TITLE = "Which tokens carried loss"
PLACES = "Section 5.6, Appendices D, F, O and V; short version: Appendices T and W"
D = DATA / "lora_runs"


def signed(x, digits=2):
    text = f"{x:.{digits}f}"
    return text[1:] if float(text) == 0 and text[0] == "-" else text


def shares(say, stored):
    z = npz(D / "mask_shares.npz")
    of = lambda name: (z[f"{name}|gram"], z[f"{name}|side"])
    part = lambda name: lambda steps: (lambda c: c[0] / c[1])(coefficients(*of(name), steps))
    whole, read = slice(None), dict(short="T.3")
    # reasoning over the rest of the response, for Sales-27B and two Coding-32B runs
    ratio = [part(run)(whole) for run in ("sales", "run-3", "run-4")]
    say("5.6", "weight of the reasoning, rest of the response = 1", "1.00 to 1.03", f"{min(ratio):.2f} to {max(ratio):.2f}", **read)
    customer, trained = part("predicted twice|real"), part("predicted twice|if trained")
    low, high = again(customer, len(of("predicted twice|real")[0]), 20000)  # with 2,000 draws the last digit is not stable
    here = f"{customer(whole):.2f} ({low:.2f} to {high:.2f})"
    say("5.6", "Sales-27B, the customer's words read", "0.17 (0.07 to 0.27)", here, **read)
    say("5.6", "  if they had been trained on", "1.13", f"{trained(whole):.2f}", **read)
    c, if_trained = coefficients(*of("sales")), part("sizes of the own words|if trained")(whole)
    say("V", "  with step sizes from the model's own words only", "-0.001", signed(c[2] / c[:2].mean(), 3), short="W")
    say("V", "  the same, if they had been trained on", "0.018", signed(if_trained, 3), short="W")
    for run, masked, on in (("Repair-30B", "-0.09", "0.96"), ("Repair-32B", "-0.12", "0.97")):
        r = stored[run]["tool_output"]
        say("5.6", f"{run}, tool output reads", masked, signed(r["read"]["share"]), summary=True, **read)
        say("5.6", "  if it had been trained on", on, signed(r["if_trained"]["share"]), summary=True, **read)
    own = [stored[run]["tool_output_sizes_of_own_words_only"] for run in ("Repair-30B", "Repair-32B")]
    own = [signed(r[k]["share"], 0) for r in own for k in ("read", "if_trained")]
    say("F", "tool output, masked and trained, sizes without it", "0 and 0", f"{own[0]} and {own[1]}", summary=True, **read)


def run(say, raw=False):
    stored = js(D / "mask_totals.json")
    shares(say, stored)
    false_masks(say, stored)
    excluded(say)
    six_steps(say, stored)
    finished(say)
    pairs_of_models(say)
