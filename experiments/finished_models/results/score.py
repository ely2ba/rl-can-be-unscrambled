"""The sealed verdicts beside the sealed answers, part by part. Nothing is chosen here: every part of every model is printed.

    python score.py                 prints what score.log shows

Right: the verdict says loss or no loss as expected; WRONG: the other; open: no answer. Firm verdicts and weak ones are kept apart. The
guess is that of somebody who knows common practice: the model's own words carry loss, everything else does not. LEAK: what the reader
said he remembered about a model before he read its weights (leaks.txt)."""

import collections
import json
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
V = json.loads((HERE / "verdicts.json").read_text())["models"]
T = json.loads((HERE / "sealed" / "truth.json").read_text())["models"]
LEAK = {
    "M19": "strong",
    "M29": "strong",
    "M01": "strong",
    "M04": "strong",
    **{k: "weak" for k in "M05 M06 M08 M15 M16 M18 M21 M22 M23 M27".split()},
}
YES = {"trained", "partly", "leans trained", "pulled", "leans pulled"}
NO = {"only read", "leans read", "no loss", "leans no loss"}
PUSH = {"pushed", "leans pushed", "not pulled (pushed or read)"}


def side(v):
    return "loss" if v in YES else "no loss" if v in NO else "pushed" if v in PUSH else None


def exp(e):
    return "loss" if e in ("loss", "loss, pulled up") else "pushed" if e == "loss, pushed down" else "no loss" if e == "no loss" else None


def firm(v):
    return v in ("trained", "partly", "only read", "pulled", "pushed", "no loss")


rows = []
for c in sorted(V):
    for p, d in V[c]["parts"].items():
        if p in ("p0b", "pb"):
            continue
        t = T[c]["parts"].get(p)
        if t is None:
            print("no truth", c, p)
            continue
        r1 = V[c]["answers_rule_1"].get(p)
        r2 = V[c]["answers_rule_2"].get(p)
        e = exp(t["expected"])
        guess = "loss" if p in ("p3a", "p3b", "p4", "p5", "p5c") else "pushed" if p == "p5r" else "no loss"

        def mark(r):
            s = side(r)
            return "open" if s is None else "no truth" if e is None else "right" if s == e else "WRONG"

        rows.append(
            dict(
                c=c,
                p=p,
                n=d["words"],
                k=d["above"],
                sure=T[c]["how_sure"].split(":")[0],
                firmness=t["firmness"],
                makers=t["makers_say"][:60],
                expected=t["expected"],
                r1=r1,
                f1=d["firm_rule_1"],
                sp=d["second_pass"],
                m1=mark(r1),
                r2=r2,
                m2=mark(r2),
                guess=guess,
                mg="no truth" if e is None else "right" if guess == e else "WRONG",
                leak=LEAK.get(c, "none"),
                firm1=firm(r1),
                firm2=firm(r2),
            )
        )
for r in rows:
    print(
        f"{r['c']} {r['p']:4s} {r['k']:5d}/{r['n']:<6d} sure={r['sure']:13s} firmness={r['firmness']:13s} expected={r['expected']:18s} rule1={str(r['r1']):14s} {r['m1']:8s} rule2={str(r['r2']):14s} {r['m2']:8s} guess {r['mg']:8s} leak={r['leak']}"
    )


def table(sel, name):
    s = [r for r in rows if sel(r)]
    out = []
    for m, f in (("m1", "firm1"), ("m2", "firm2")):
        C = collections.Counter((r[m], "firm" if r[f] else "weak") for r in s)
        out.append(" ".join(f"{a}/{b} {n}" for (a, b), n in sorted(C.items())))
    G = collections.Counter(r["mg"] for r in s)
    print(
        f"{name}: parts {len(s)}, models {len({r['c'] for r in s})} | rule 1: {out[0]} | rule 2: {out[1]} | guess without weights: {dict(G)}"
    )


print()
for nm, sel in (
    ("firmness strong or fair", lambda r: r["firmness"] in ("strong", "fair")),
    ("... of them n>=20", lambda r: r["firmness"] in ("strong", "fair") and r["n"] >= 20),
    ("... of them not the last answer", lambda r: r["firmness"] in ("strong", "fair") and r["p"] not in ("p5", "p5c", "p5r")),
    ("... explicit models only", lambda r: r["firmness"] in ("strong", "fair") and r["sure"] == "explicit"),
    (
        "... explicit, without the last answer",
        lambda r: r["firmness"] in ("strong", "fair") and r["sure"] == "explicit" and r["p"] not in ("p5", "p5c", "p5r"),
    ),
    ("weak", lambda r: r["firmness"] == "weak"),
    ("expected only", lambda r: r["firmness"] == "expected only"),
    ("open", lambda r: r["firmness"] == "open"),
    ("no leak, strong or fair", lambda r: r["leak"] == "none" and r["firmness"] in ("strong", "fair")),
    (
        "no leak, strong or fair, without last answer",
        lambda r: r["leak"] == "none" and r["firmness"] in ("strong", "fair") and r["p"] not in ("p5", "p5c", "p5r"),
    ),
    ("where the guess is wrong", lambda r: r["mg"] == "WRONG"),
):
    table(sel, nm)
