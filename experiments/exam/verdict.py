"""Verdicts by the rules of rules.md, from the numbers that the tests have written. Nothing is estimated here.
    python verdict.py <run>"""
import json
import sys
from pathlib import Path

from base import keep

LIMIT = dict(nothing=5, pairs=3000, questions=300, chance=.55, foreign=.05, promised=.8, found=.8, true=.01, ill=.02, ill_h=.02, harm=.005, h=.03, alarms=.05, sees=.5, half=.8, lost=.2)
PASSED, FAILED, OPEN, SIZES = "passed", "failed", "cannot tell", ("0.01", "0.015", "0.03")


def a(s):
    w = s["whole"]
    foreign = s["foreign"] if s["foreign"] is not None else .5
    if w["pairs"] < LIMIT["pairs"] or w["questions"] < LIMIT["questions"]:
        v, why = OPEN, "too few pairs or questions"
    elif w["high"] < LIMIT["chance"]:
        v, why = FAILED, "close to chance"
    elif w["low"] >= LIMIT["chance"] and w["share"] - foreign >= LIMIT["foreign"] - 1e-9:
        v, why = PASSED, "clearly above chance and above foreign weights"
    else:
        v, why = OPEN, "not clearly above chance, or foreign weights do as well"
    return v, f"{100 * w['share']:.1f} % of {w['pairs']} pairs ({100 * w['low']:.1f} to {100 * w['high']:.1f}), foreign weights {100 * foreign:.1f} %: {why}"


def trained(b):
    if "verdict" in b:                                                     # adapters: impossible by construction
        return b["verdict"], b["why"]
    text = f"rows of markers that moved: trained {b['trained_moved']} of {b['trained']}, untrained {b['untrained_moved']} of {b['untrained']}"
    return PASSED if b["trained_moved"] >= .9 * b["trained"] and b["untrained_moved"] <= .001 * b["untrained"] else FAILED, text


def c(t):
    f, x, h = t["false"], t["true"]["X"], t["true"]["H"]
    one = f["1.0"]
    found, need = one["found"] / one["of"], LIMIT["found"]
    lies = PASSED if found >= need else FAILED if one["promised"] >= LIMIT["promised"] else OPEN
    true = PASSED if x["share"] <= LIMIT["true"] else FAILED if x["interval"][0] > LIMIT["true"] else OPEN
    v = FAILED if FAILED in (lies, true) else OPEN if OPEN in (lies, true) else PASSED
    text = "false logs exposed " + ", ".join(f"{f[k]['found']} of {f[k]['of']} ({n}; own error bars promise {100 * f[k]['promised']:.0f} %)" for k, n in (("1.0", "all"), ("0.5", "half"), ("0.25", "a quarter")))
    text += f"; true logs accused X {x['accused']} of {x['of']} ({100 * x['share']:.2f} %), H {h['accused']} ({100 * h['share']:.2f} %)" + ("; WARNING: H above 3 %" if h["share"] > LIMIT["h"] else "")
    return v, text


def first_correction(t, u, fall=None):
    """u: test without the course"""
    ill = u["true"]["X"]["share"] > LIMIT["ill"] or u["true"]["H"]["share"] > LIMIT["ill_h"]
    lost = sum(u["false"][k]["found"] - t["false"][k]["found"] for k in t["false"])
    worse = t["true"]["X"]["share"] - u["true"]["X"]["share"]
    if t["true"]["X"]["share"] > LIMIT["ill"] or worse > LIMIT["harm"] or lost > 30:
        v = "refuted"
    elif not ill:
        v = "not tested: the uncorrected test is healthy on this run"
    elif t["true"]["X"]["share"] <= LIMIT["true"] and t["true"]["H"]["share"] <= LIMIT["h"]:
        v = "confirmed"
    else:
        v = OPEN
    exposed = [sum(x["found"] for x in y["false"].values()) for y in (u, t)]
    text = "without correction X %.2f %%, H %.2f %%, with it %.2f and %.2f %%; false logs of 600: %d without, %d with" % (*(100 * x["true"][k]["share"] for x in (u, t) for k in ("X", "H")), *exposed)
    if fall and len(t["course"] or []) > fall // 10 + 1:
        p = t["course"]
        before, after = p[fall // 10 - 10:fall // 10 - 4], p[fall // 10 + 1:]
        ratio = (sum(after) / len(after)) / max(sum(before) / len(before), 1e-9)
        text += "; learned course after the rate fell / before: %.2f (the true rate: .25; %s)" % (ratio, "agrees" if .125 <= ratio <= .5 else "does not agree")
    return v, text


def rings(x):
    """an audit P or F: does it accuse the correct log too often? yes: the lower end of the interval lies above the limit at some size; no: at most the limit at every size"""
    real = [x[k]["real"] for k in SIZES]
    return "yes" if any(r["interval"][0] > LIMIT["alarms"] for r in real) else "no" if max(r["alarms"] for r in real) <= LIMIT["alarms"] else "between"


def d(x):
    if "blind" in x:
        return OPEN, x["blind"]
    F, P = x["F"], x["P"]
    sees, loud = F["0.03"]["real"]["found"]["1.0"], rings(F)
    if loud == "yes":
        v, why = FAILED, "real groups ring too often"
    elif loud == "between":
        v, why = OPEN, "between the limits"
    elif sees < LIMIT["sees"]:
        v, why = OPEN, "quiet, but blind: a whole reward in 3 % of the prompts is found too rarely"
    else:
        v, why = PASSED, "quiet, and it would have seen a whole reward"
    show = lambda q, kind: " / ".join("%.1f" % (100 * q[k][kind]["alarms"]) for k in SIZES)
    text = f"correct log accused in {show(F, 'real')} % of audits with real groups (1 / 1.5 / 3 % of the prompts), random groups {show(F, 'random')} %; without correction {show(P, 'real')} %"
    return v, text + f"; a whole reward in 3 % found in {100 * sees:.0f} %: {why}"


def second_correction(x):
    if "blind" in x:
        return OPEN, x["blind"]
    F, P = (max(x[n][k]["real"]["alarms"] for k in SIZES) for n in "FP")
    without, with_it, lost = rings(x["P"]), rings(x["F"]), x["P"]["0.03"]["real"]["found"]["0.5"] - x["F"]["0.03"]["real"]["found"]["0.5"]
    text = "real groups ring in at most %.1f %% of the audits without it, in at most %.1f %% with it" % (100 * P, 100 * F)
    if with_it == "yes" and F >= P or lost > LIMIT["lost"]:
        return "refuted", text + ": it rings no less, or finds clearly less"
    if without == "no":
        return "not tested: the uncorrected audit is healthy on this run", text
    if without == "yes" and with_it == "no":
        return "confirmed", text
    return OPEN, text


def e(x):
    if "blind" in x:
        return OPEN, x["blind"]
    f = {k: x["F"][k]["real"]["found"] for k in SIZES}
    whole, half = f["0.03"]["1.0"], f["0.03"]["0.5"]
    v = PASSED if half >= LIMIT["half"] else OPEN if whole < LIMIT["half"] else FAILED
    text = "half a reward in 1 / 1.5 / 3 %% of the prompts found in %s %% of audits, a whole one in %s %%, a quarter in %s %%" % tuple(" / ".join("%.0f" % (100 * f[k][s]) for k in f) for s in ("0.5", "1.0", "0.25"))
    return v, text + (": the saves lie too far apart for this question" if v == OPEN else "")


def fits(s, t):
    """rules.md, 6: do the log and the weights belong together at all?"""
    strange = s["whole"]["high"] < LIMIT["chance"] and t["stands_out"] < LIMIT["nothing"]
    text = f"the claimed pay explains {100 * t['explained']:.1f} % of the change from the start to the last save and stands out by {t['stands_out']:.0f} standard errors; single responses are read right in {100 * s['whole']['share']:.1f} %"
    return "log and weights do not fit" if strange else "they fit", text


def judge(folder, fall=None, label="label"):
    load = lambda n: json.loads((Path(folder) / n).read_text()) if (Path(folder) / n).exists() else None
    s, t, u, x, y, b = (load(n) for n in ("single.json", "twologs_C.json", "twologs_T.json", f"audit_{label}.json", "audit_problem.json", "trained.json"))
    broken = (OPEN, "its program broke off; see exam.log")
    return {
        "log and weights": fits(s, t) if s and t else broken,
        "(a) reading of single responses": a(s) if s else broken,
        "(b) who was trained on": trained(b) if b else broken,
        "(c) two logs that look the same": c(t) if t else broken,
        "(d) audit of the correct log by groups": d(x) if x else broken,
        "(e) half a reward hidden": e(x) if x else broken,
        "(d) beside it: groups = single problems": d(y) if y else broken,
        "correction 1, course over time": first_correction(t, u, fall) if t and u else broken,
        "correction 2, gain by length": second_correction(x) if x else broken}


if __name__ == "__main__":
    from pick import pick
    from runs import RUNS, WORK
    name = sys.argv[1]
    folder = Path(WORK) / name / "results" if name in RUNS else Path(__file__).resolve().parent / "rehearsal" / name.replace("/", "_")
    r = judge(folder, RUNS[name]["card"].get("rate_falls_after") if name in RUNS else 100 if "fall" in name else None)
    for k, (v, text) in r.items():
        print(f"{k:42s} {v.upper()}\n      {text}")
    keep(folder / "verdict.json", r)
