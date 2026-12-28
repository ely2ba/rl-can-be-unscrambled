"""The words of a case as text.
python show_text.py <case folder> 17 18                    prints these answers, thinking and rest apart, with their lines in
reading.npz if it is there
python show_text.py <case folder> --has "some words"       which answers hold these words in the thinking (--rest: after it)? Writes
their numbers to --out (has.npy), to be used with read_case.py --set"""

import argparse
from pathlib import Path
import numpy as np

p = argparse.ArgumentParser()
p.add_argument("case")
p.add_argument("answers", nargs="*", type=int)
p.add_argument("--has")
p.add_argument("--rest", action="store_true")
p.add_argument("--out", default="has.npy")
p.add_argument("--shared")
a = p.parse_args()
here = Path(__file__).resolve().parent
shared = Path(a.shared) if a.shared else here.parent.parent / "shared" / here.name
log = dict(np.load(Path(a.case) / "log.npz"))
z = np.load(shared / "pieces.npz")
words = np.load(shared / "words.npy")
raw, start = z["bytes"].tobytes(), z["start"]
at = np.searchsorted(words, log["token"])
edge = np.r_[0, np.cumsum(np.bincount(log["who"], minlength=len(log["step"])))]


def text(i, part):
    w = at[edge[i] : edge[i + 1]][log["part"][edge[i] : edge[i + 1]] == part]
    return b"".join(raw[start[k] : start[k + 1]] for k in w).decode(errors="replace")


for i in a.answers:
    print(
        f"\n=== answer {i}: step {log['step'][i]}, question {log['question'][i]}, grade {log['grade'][i]:.3f}, drawn "
        f"{log['draws'][i]} times, {log['length'][i]} words"
    )
    f = Path(a.case) / "reading.npz"
    if f.exists():
        r = np.load(f)
        print(
            f"    told pay {r['told'][i]:+.2f}, read {r['pay'][i]:+.2f} +-{r['error'][i]:.2f}; thinking {r['thinking'][i]:.2f} "
            f"+-{r['thinking_error'][i]:.2f}"
        )
    print("--- thinking\n" + text(i, 0) + "\n--- rest\n" + text(i, 1))
if a.has:
    hit = np.array([i for i in range(len(log["step"])) if a.has.lower() in text(i, int(a.rest)).lower()], int)
    np.save(a.out, hit)
    print(f"{len(hit)} of {len(log['step'])} answers hold it, {(log['draws'][hit] > 0).sum()} of them drawn; numbers written to {a.out}")
    print(
        "in %d questions some answers hold it and some don't"
        % sum(0 < np.isin(np.flatnonzero(log["question"] == q), hit).mean() < 1 for q in np.unique(log["question"]))
    )
