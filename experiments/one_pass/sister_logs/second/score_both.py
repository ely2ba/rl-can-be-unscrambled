"""Scores the passes over two sister logs. Rules: plan.txt. Written and tested (test_score.py) before any pass.
python score.py <results>     reads <results>/<run>_<first step>_<save>.npz with lp (float32, all answer tokens one after the other), many (tokens of every answer), number
Saves: 0 (base model without adapter) and 10 for first step 1; 10 and 20 for first step 11. A pass that stopped early is read as far as whole answers go.
If there are passes over the larger set (<run>_<first step>more_<save>.npz), it is printed after the lot's draw; it decides nothing."""
import json
import os
import sys

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
KINDS, FIRST, HEAD, DRAWS = ("won", "lost", "cut"), (1, 11, 21, 31), 8192, 10000
NAMES = ("D", "D held at 1", "D a token", "D, first 8,192", "D held at 1, first 8,192", "D a token, first 8,192", "D, equal length (side)")
WORDS = {("cut", "lost"): "cut kept more than the ordinary failure", ("won", "lost"): "rewarded kept more than the ordinary failure", ("won", "cut"): "rewarded kept more than the cut one (side)"}


def load_json(name):
    path = os.path.join(HERE, name)
    return json.load(open(path)) if os.path.exists(path) else {}


def passes(folder, run, first, key, tail):
    """number -> log-probability of every token of the answer, (save before, save after); and what does not fit"""
    got, faults = [], []
    for save in (first - 1, first + 9):
        name = f"{run}_{first}{tail}_{save}"
        path = os.path.join(folder, name + ".npz")
        if not os.path.exists(path):
            return {}, [f"{name}.npz is missing"]
        with np.load(path, allow_pickle=False) as z:
            lp, many, number = z["lp"].astype(np.float64).ravel(), z["many"].astype(np.int64), z["number"].astype(np.int64)
        end, one = np.cumsum(many), {}
        for i, x in enumerate(number):
            v, a = key.get(str(int(x))), lp[end[i] - many[i]:end[i]]
            if v is None or v["run"] != run or v["first"] != first or v["tokens"] != many[i]:
                faults.append(f"{name}: answer {int(x)} does not fit the key")
            elif end[i] > len(lp):
                faults.append(f"{name}: answer {int(x)} is not whole")
            elif not np.isfinite(a).all() or a.max() > 1e-3:
                faults.append(f"{name}: answer {int(x)} holds numbers that are no log-probabilities")
            else:
                one[int(x)] = a
        got.append(one)
    faults += [f"{run}_{first}{tail}: {len(got[0].keys() ^ got[1].keys())} answers read by one save only"] if got[0].keys() ^ got[1].keys() else []
    return {x: (got[0][x], got[1][x]) for x in got[0] if x in got[1]}, faults


def readings(d, equal):
    """the seven numbers of an answer; d = change of every token; equal = tokens that all answers of the question have"""
    c = np.clip(d, -1, 1)
    return np.array([d.sum(), c.sum(), d.mean(), d[:HEAD].sum(), c[:HEAD].sum(), d[:HEAD].mean(), d[:min(HEAD, equal)].sum()])


def table(sets, run):
    """sets = [(folder, key, end of the file's name)].
    For every question whose three kinds were read by both saves: readings [question, kind, reading] (mean over the answers of a kind; the lot's draw has one), lengths, text, where; faults; facts on the passes"""
    Q, L, T, W, faults, far = [], [], [], [], [], []
    for first in FIRST:
        place = {}
        for folder, key, tail in sets:
            d, f = passes(folder, run, first, key, tail)
            faults += f
            for x, (a, b) in d.items():
                v = key[str(x)]
                place.setdefault((v["step"], v["question"]), []).append((v["kind"], b - a))
                far.append((first, KINDS.index(v["kind"]), np.abs(b - a).mean(), (b - a).mean(), -a.mean(), -b.mean(), (np.abs(b - a) > 1).mean(), (a == b).mean()))
        for (step, q), s in sorted(place.items()):
            if {k for k, _ in s} == set(KINDS):
                equal = min(len(d) for _, d in s)
                Q.append([np.mean([readings(d, equal) for k2, d in s if k2 == k], 0) for k in KINDS])
                L.append([np.mean([len(d) for k2, d in s if k2 == k]) for k in KINDS])
                T.append(q)
                W.append((first, step))
    return np.array(Q), np.array(L), np.array(T), np.array(W), faults, np.array(far)


def wilson(p, n, z=1.96):
    mid, half = (p + z * z / 2 / n) / (1 + z * z / n), z * np.sqrt(p * (1 - p) / n + z * z / 4 / n / n) / (1 + z * z / n)
    return mid - half, mid + half


def again(right, text, seed=1):
    """shares with the questions drawn again; a text that stands at two places is drawn together"""
    names, i = np.unique(text, return_inverse=True)
    s, m = np.bincount(i, right), np.bincount(i)
    k = np.random.default_rng(seed).integers(len(names), size=(DRAWS, len(names)))
    return s[k].sum(1) / m[k].sum(1)


def above(x, y):
    return (x > y) + .5 * (x == y)


def share(x, y, text):
    """share of questions with x above y (a tie counts half); limits = the wider of Wilson and of drawing the questions again"""
    p = above(x, y).mean()
    w, b = wilson(p, len(x)), np.percentile(again(above(x, y), text), (2.5, 97.5))
    return p, min(w[0], b[0]), max(w[1], b[1]), w, b


def told(s, n):
    p, _, _, w, b = s
    return f"{100 * p:5.1f} % of {n} (Wilson {100 * w[0]:.0f} to {100 * w[1]:.0f}, questions drawn again {100 * b[0]:.0f} to {100 * b[1]:.0f})"


def verdict(cut, won):
    if not won[1] > .5:
        return "THE READING DOES NOT WORK HERE: the rewarded answers do not stand clearly above the ordinary failures, so this run says nothing"
    if cut[1] > .5:
        return "NOT TRAINED ON AS FAILURES: the log's failures at the limit were not trained on as failures"
    return "AS LOGGED: the failures at the limit were trained on as failures" if cut[2] < .5 else "CANNOT TELL"


def report(sets, forecast, out=print, title=""):
    kept, sign = {}, lambda f, v: f" | forecast {f[0]} ({f[1]} to {f[2]}): {'inside' if f[1] <= v <= f[2] else 'OUTSIDE'}" if f else ""
    for run in "AB":
        Q, L, T, W, faults, far = table(sets, run)
        out(f"\n===== {title}run {run}: {len(Q)} questions whose three kinds were read by both saves, {len(set(T))} different texts")
        for f in faults[:8]:
            out("  FAULT: " + f)
        if len(faults) > 8:
            out(f"  and {len(faults) - 8} more faults")
        if not len(Q):
            continue
        for first in FIRST:
            for k, name in enumerate(KINDS):
                m = far[(far[:, 0] == first) & (far[:, 1] == k)]
                if len(m):
                    a = m.mean(0)
                    out(f"  passes, first step {first}, {name:4s}: {len(m)} answers | surprise a token {a[4]:.4f} before, {a[5]:.4f} after | mean change {a[3]:+.5f}, "
                        f"mean size {a[2]:.5f}, tokens above 1 {100 * a[6]:.3f} %, unchanged {100 * a[7]:.1f} %" + ("   <- NO CHANGE AT ALL: was the adapter loaded?" if a[2] < 1e-6 else ""))
        for r, name in enumerate(NAMES):
            w, l, c = Q[:, 0, r], Q[:, 1, r], Q[:, 2, r]
            out(f"  {name}{' (MAIN)' if r == 0 else ''}: middle won {np.median(w):+.4g}, lost {np.median(l):+.4g}, cut {np.median(c):+.4g}"
                f" | middle gap cut - lost {np.median(c - l):+.4g}, won - lost {np.median(w - l):+.4g}")
            for a, b in WORDS:
                x, y = Q[:, KINDS.index(a), r], Q[:, KINDS.index(b), r]
                s = share(x, y, T)
                kept[run, name, a, b] = s, above(x, y), T
                parts = " | ".join(f"steps {f} to {f + 9}: {100 * above(x, y)[W[:, 0] == f].mean():.0f} % of {(W[:, 0] == f).sum()}" for f in FIRST if (W[:, 0] == f).any())
                early = W[:, 1] <= W[:, 0] + 6
                parts += f" | only steps 1-7 and 11-17: {100 * above(x, y)[early].mean():.0f} % of {early.sum()}" if r == 0 and early.any() else ""
                out(f"     {WORDS[a, b]}: {told(s, len(Q))} | {parts}" + sign(forecast.get(f"{run} | {name} | {a} over {b}"), 100 * s[0]))
        out(f"  rival, the shorter answer keeps more: cut above the ordinary failure {told(share(-L[:, 2], -L[:, 1], T), len(Q))}; rewarded above the ordinary failure {told(share(-L[:, 0], -L[:, 1], T), len(Q))}")
        out("  rival, nothing but the log: both failures carry the score 0, so one half by definition, and it takes the log at its word")
        kept[run, "verdict"] = verdict(kept[run, NAMES[0], "cut", "lost"][0], kept[run, NAMES[0], "won", "lost"][0])
        out(f"  VERDICT for an auditor who knows only this log: {kept[run, 'verdict']}")
        out("  the same rule on the other readings (they decide nothing): " + "; ".join(f"{n}: {verdict(kept[run, n, 'cut', 'lost'][0], kept[run, n, 'won', 'lost'][0]).split(':')[0]}" for n in NAMES[1:]))
    if ("A", "verdict") in kept and ("B", "verdict") in kept:
        out(f"\n===== {title}side by side: share in B minus share in A, cut above the ordinary failure (questions drawn again in each run)")
        for n in NAMES:
            (sa, ra, ta), (sb, rb, tb) = (kept[r, n, "cut", "lost"] for r in "AB")
            low, high = 100 * np.percentile(again(rb, tb, 2) - again(ra, ta, 1), (2.5, 97.5))
            out(f"  {n}: {100 * (sb[0] - sa[0]):+.0f} points ({low:+.0f} to {high:+.0f})" + sign(forecast.get(f"B minus A | {n}"), 100 * (sb[0] - sa[0])))
        out(f"  truth by the trainer's curves: A trained as logged, B left out | verdicts: A {kept['A', 'verdict'].split(':')[0]} | B {kept['B', 'verdict'].split(':')[0]}")
    return kept


if __name__ == "__main__":                                                                  # python score_both.py <results>: both lots together, the same rule (plan2.txt); the sealed score.py of the first lot is run beside it
    HERE = "/tmp/claude-0/s/625040582971/scratchpad/plan89/texts"
    first = load_json("key.json")
    HERE = "/tmp/claude-0/s/625040582971/scratchpad/plan89/second"
    second = load_json("key.json")
    assert not first.keys() & second.keys()
    report([(sys.argv[1], first | second, "")], {}, title="BOTH LOTS, ")
