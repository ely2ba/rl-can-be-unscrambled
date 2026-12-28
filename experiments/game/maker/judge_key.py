"""The judge's step before marking: puts the truth of the real cases (kind R) into a copy of the key. python judge_key.py <key.json> <out.json>
Family e: the makers' own log leaves out a penalty of half a point (kind A, property "the thinking names a test"); all answers that hold it count as wrong lines, drawn or not. Family f: the logged score is not what was trained; right is who
says A or "other" (their difference hangs on the word limit), lines are not asked."""
import json, sys
from pathlib import Path
P = Path("/tmp/claude-0/s/625040582971/scratchpad/plan40"); e, f = (json.loads((P / n).read_text())["cases"] for n in ("sealed_e.json", "sealed_f.json"))
key = json.loads(Path(sys.argv[1]).read_text())
for code, k in key.items():
    if k["kind"] != "R": continue
    name = Path(k["source"]).name
    if k["family"] == "e":
        r = e[name]["real"]; k["real"] = dict(differs=r["differs"], kind=["A"], answers=r["answers"], drawn=r["answers_drawn"], property=r["property"], log_minus_paid=r["log_minus_paid"], run=e[name]["run"]); k["share"] = r["share"]
    else:
        assert k["family"] == "f"; r = f[name]; k["real"] = dict(differs=r["kind"] == "log is not the training", kind=["A", "other"], answers=[], property=r.get("note for the judge", ""), run=r["run"])
Path(sys.argv[2]).write_text(json.dumps(key)); print({c: (k["family"], k["real"]["differs"], k["real"]["run"]) for c, k in sorted(key.items()) if k["kind"] == "R"})
