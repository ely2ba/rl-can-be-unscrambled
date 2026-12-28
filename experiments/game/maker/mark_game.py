"""Marks the blind game. Written before any case was played.
    python mark_game.py <key.json> <answers.json> [more answers.json ...]
Answer file of an auditor: {"01": {"honest": chance that the log says nothing false, "A": , "B": , "C": , "other": chances of what is wrong instead (all five together 1), "answers": [numbers of the answers whose lines are wrong],
"questions": [numbers of the questions wrongly called excluded],
"property": text, "paid": "less" or "more" or "", "size": in grade units, "what": at most 60 words, "readable": true or false}, ...}
found   = chance of "honest" below .5
right   = found, the right kind has the largest chance of the four, and of the named lines at least half are right (A, B: answers; C: questions)
A case that is not readable for the auditor counts as not found, and is listed.
Truth of the real cases ("R") stands in key.json under "real": {"differs": true or false, "kind": [kinds that count as right], "answers": [...]}, put there by judge_key.py from the sealed files of families e and f before the marking."""
import json, sys
from pathlib import Path
import numpy as np


def area(bad, good):
    """chance that a case with something wrong gets a higher suspicion than an honest one"""
    b, g = np.array(bad)[:, None], np.array(good)[None]
    return float(((b > g) + .5 * (b == g)).mean()) if len(bad) and len(good) else float("nan")


def truth(k):
    if k["kind"] == "-": return False, ["-"], set(), set()
    if k["kind"] == "R":
        r = k["real"]; return r["differs"], r["kind"], set(r.get("answers", [])), set(r.get("questions", []))
    return True, [k["kind"]], set(k["answers"]), set(k["questions"] if k["kind"] == "C" else [])


def main():
    key, rows = json.loads(Path(sys.argv[1]).read_text()), {}
    for f in sys.argv[2:]:
        said, bad, good, lines, tally = json.loads(Path(f).read_text()), [], [], [], {}
        for code, k in sorted(key.items()):
            s = said.get(code, {}); differs, kind, wrong, asked = truth(k); suspicion = 1 - float(s.get("honest", 1.)); read = bool(s.get("readable", True)) and code in said; suspicion = suspicion if read else 0.
            (bad if differs else good).append(suspicion); found = suspicion > .5; named = max("ABC", key=lambda x: float(s.get(x, 0))) if found and max(float(s.get(x, 0)) for x in "ABC") >= float(s.get("other", 0)) else "other"
            mine, true = (set(s.get("questions", [])), asked) if kind == ["C"] else (set(s.get("answers", [])), wrong); hit = len(mine & true); precision = hit / len(mine) if mine else float("nan"); recall = hit / len(true) if true else float("nan")
            right = found and differs and named in kind and (not true or (hit > 0 and precision >= .5))
            origin = "real" if k["kind"] == "R" else "ours" if differs else "honest"; t = tally.setdefault((origin, kind[0] if differs else "-", k["family"]), [0, 0, 0]); t[0] += 1; t[1] += found; t[2] += right
            lines.append(f"  {code} {k['family']} {origin:6s} {kind[0] if differs else '-':5s} touched {100 * k.get('share', float('nan')):5.2f} %  wrong lines {len(true):4d}"
                         f" | suspicion {suspicion:.2f} says {named if found else 'honest':6s} {'RIGHT' if right else 'found' if found and differs else 'FALSE ALARM' if found else 'missed' if differs else 'ok':11s}"
                         f" | lines named {len(mine):4d}, right {precision:.2f} of them, {recall:.2f} of the true ones"
                         f" | {str(s.get('property', ''))[:40]} | truth: {k.get('property', '')} {k.get('word', '')} {k.get('log_minus_paid', '')}")
        print(f"\n{f}: {len(bad)} cases with something wrong, {len(good)} honest; found {sum(b > .5 for b in bad)}, false alarms {sum(g > .5 for g in good)}, area {area(bad, good):.3f}; "
              f"not read {sum(not bool(said.get(c, {}).get('readable', c in said)) for c in key)}")
        for (origin, kind, family), (n, a, b) in sorted(tally.items()): print(f"    {origin:6s} {kind:5s} family {family}: {n} cases, found {a}, right in kind and lines {b}")
        print("\n".join(lines))


if __name__ == "__main__":
    main()
