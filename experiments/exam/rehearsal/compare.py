"""The rehearsal in one table: what the package found on the runs of the paper, with the paper's numbers beside it. Reads the results that the programs have left in rehearsal/<run>/ (practice: copied there from its work folder).
    python rehearsal/compare.py > rehearsal/results.txt"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PAPER = {"r30-1 C": "200 199 168 | X 21 H 6 of 2897", "r30-2 C": "194 106 27 | X 14 H 3 of 3331", "r32 C": "197 182 109 | X 7 H 57 of 3058", "r30-1 T": "200 198 165 | X 24 H 9 of 2897",
         "r30-2 T": "190 95 20 | X 17 H 9 of 3331", "r32 T": "196 159 77 | X 463 H 531 of 3058"}
AUDIT = {"r32 P": "12.8 26.5 59.8", "r32 F": "3.0 2.2 1.5", "r30-1 P": ".5 2.5 2.2", "r30-1 F": ".5 1.8 1.0"}
NAMES = ["r30-1", "r30-2", "r32"] + [r + "/" + d for d in "mn" for r in ("r30-1", "r30-2", "r32", "r30-1fall", "r30-1uneven", "r32uneven")] + ["r30-1fall", "practice"]
load = lambda f: json.loads(f.read_text()) if f.exists() else None


def show(name):
    folder = HERE / name.replace("/", "_")
    for reader in "CT":
        r = load(folder / f"twologs_{reader}.json")
        if r:
            false, true = r["false"].values(), r["true"]
            line = " ".join(str(v["found"]) for v in false) + f" | X {true['X']['accused']} H {true['H']['accused']} of {true['X']['of']}"
            more = f"promised {' '.join('%.2f' % v['promised'] for v in false)} | signal {r['stands_out']:.0f}, explained {r['explained']:.3f}"
            print(f"(c) {name:15s} {reader}: {line:35s}", "paper: " + PAPER[f"{name} {reader}"] if f"{name} {reader}" in PAPER else "", "|", more)
            if r["course"]:
                print(" " * 24 + "learned course, every ten steps: " + " ".join("%.2f" % x for x in r["course"]))
    r = load(folder / "single.json")
    if r:
        w = r["whole"]
        print(f"(a) {name:15s}  : {100 * w['share']:.1f} % ({100 * w['low']:.1f} to {100 * w['high']:.1f}) of {w['pairs']} pairs | foreign weights {100 * r['foreign']:.1f} % | by distance:",
              ", ".join(f"{x['responses']}: {100 * x['share']:.0f}" for x in sorted(r["stretches"], key=lambda x: x["responses"]) if x["pairs"] > 200)[:80])
    for label in ("label", "problem"):
        r = load(folder / f"audit_{label}.json")
        for n in "PF" if r else "":
            alarms, found = (" ".join("%.1f" % (100 * f(r[n][k])) for k in ("0.01", "0.015", "0.03")) for f in (lambda x: x["real"]["alarms"], lambda x: x["random"]["alarms"]))
            half, whole = (" ".join("%.2f" % r[n][k]["real"]["found"][s] for k in ("0.01", "0.015", "0.03")) for s in ("0.5", "1.0"))
            old = "| paper's readings: " + AUDIT[f"{name} {n}"] if label == "label" and f"{name} {n}" in AUDIT else ""
            print(f"(d) {name:15s} {n}: real groups by {label} {alarms} % | random {found} % | (e) half a reward found {half}, a whole one {whole}", old)
    r = load(folder / "trained.json")
    if r:
        print(f"(b) {name:15s}  :", r["why"] if "why" in r else f"rows of markers that moved: trained {r['trained_moved']} of {r['trained']}, untrained {r['untrained_moved']} of {r['untrained']}")


if __name__ == "__main__":
    for n in NAMES:
        show(n)
