"""Which words did the training touch, and how strongly? Asked of the weights, not of the log.

    python words.py <sales folder> <coding folder>        folders as sales.py and apollo.py fetch them

    sales (27B)    the model thinks; it speaks or calls a tool; others speak (customer, files, tools); and its own earlier turns stand
                   again in every later one. The log says: every own word once, all others never.
    coding (32B)   the reasoning, and what comes after it. The log says: both.

A mask set wrongly would show here: the customer's words trained, every turn trained again and again, or the reasoning trained
although it is said that it was not. The change of the weights in a step, seen along the one direction of read.py, is the sum over
kinds of c(kind) x [sum over responses i of a_i x push of the words of this kind in response i]. c = 1: trained in full, 0: never
trained. c is one least-squares fit over all steps. 95% intervals: steps drawn again. No model is run.

writes  WORK/masks/words.json, words_steps.npz (the normal equations of every step)"""

import json
import os
import sys
from pathlib import Path

import numpy as np
from apollo import Apollo
from read import Direction, centre, sides, unsmear
from sales import MANY, SEEDS, STEPS, Sales

WORK = Path(os.environ.get("WORK", "work"))

KINDS = ("thinks", "speaks or calls a tool", "others speak", "its earlier thinking, again", "its earlier speech, again")


def lot(change, pushes, own):
    """One step. change: what was measured; pushes: for every kind what it would have done, trained in full; own: the kinds that should be trained (they give the unit)."""
    g = np.stack(pushes, 1)
    g, y = g / np.linalg.norm(g[:, own].sum(1)), change / np.linalg.norm(change)
    return g.T @ g, g.T @ y


KEPT = []  # the equations of every step, set after set


def strengths(lots, own, tries=2000):
    KEPT.append(lots)
    a, b, dice = np.array([x for x, _ in lots]), np.array([y for _, y in lots]), np.random.default_rng(0)
    solve = lambda i: (lambda c: c / c[own].mean())(np.linalg.solve(a[i].sum(0), b[i].sum(0)))
    low, high = np.quantile([solve(dice.integers(len(a), size=len(a))) for _ in range(tries)], [0.025, 0.975], axis=0)
    return np.stack([solve(slice(None)), low, high], 1)


def sales(folder):
    x = Sales(folder)
    several = lambda s, k: (lambda p, q: len(set(p[q])) > 1)(*(x.log[s][n][k * MANY : (k + 1) * MANY] for n in ("problem", "paid")))
    at, lots = [(s, k) for s in SEEDS for k in range(STEPS) if several(s, k)], []
    of = {s: Direction([x.step(*q) for q in at if q[0] != s], ridge=30.0) for s in SEEDS}  # never from the run that is read
    for s, k in at:
        z, now = x.all[s], slice(k * MANY, (k + 1) * MANY)
        here = slice(*np.searchsorted(z["episode"], (now.start, now.stop)))
        _, seen = x.prints(s, k)
        words = x.words[seen]
        place = np.minimum(np.searchsorted(words, z["word"][here]), len(words) - 1)
        known = words[place] == z["word"][here]  # words that the model itself wrote in this step
        pay = np.where(z["paid"][now], z["pay"][now], 0)[z["episode"][here] - now.start]
        usual = np.bincount(place[known & (z["kind"][here] < 2)], minlength=len(words))
        pushes = []
        for j in range(len(KINDS)):
            q = known & (z["kind"][here] == j)
            v = np.bincount(place[q], pay[q] * z["weight"][here][q], len(words))
            pushes.append((v - v.sum() * usual / usual.sum()) / x.usual[s][k])
        lots.append(lot(x.own[s][k][seen] @ of[s].w, pushes, [0, 1]))
    return strengths(lots, [0, 1]), len(at)


def thought(word, answer):
    """True for the words up to the last end of the thinking (</think> or </thinking>) of every answer; for all, if there is none."""
    out = np.ones(len(word), bool)
    for i in np.unique(answer):
        q = np.flatnonzero(answer == i)
        end = np.flatnonzero((word[q][:-1] == 524) & np.isin(word[q][1:], (27963, 83360)))
        out[q[end[-1] :] if len(end) else []] = False
    return out


def apollo(folder, runs=(("run-3", 61, 157), ("run-4", 61, 116))):
    x, lots = Apollo(folder), {}
    x.listen(runs[0][0], range(*runs[0][1:]))
    for n, (run, first, last) in enumerate(runs):
        steps = {s: q for s in range(first, last) if (q := x.step(run, s)).live}
        if n == 0:
            half = sorted(steps)[len(steps) // 2]
            whole, early, late = (
                Direction(steps.values()),
                Direction([q for s, q in steps.items() if s < half]),
                Direction([q for s, q in steps.items() if s >= half]),
            )
        lots[run] = []
        for s in steps:
            u = (whole if n else late if s < half else early).w.reshape(
                -1, 32
            )  # never from the half that is read; the second run with the direction of the first
            a, now = np.load(folder / f"answers {run} {s}.npz"), x.b(run, s)
            m, pay, first_part = (
                unsmear(x.b(run, s + 1) - now, now - x.b(run, s - 1)),
                np.zeros(len(a["pay"])),
                thought(a["word"], a["answer"]),
            )
            pay[a["paid"]] = centre(a["pay"], a["problem"], a["paid"])
            push = np.stack(
                [pay @ sides(a["answer"], a["word"], np.where(q, a["weight"], 0), x.rows, len(pay)) for q in (first_part, ~first_part)], 1
            )
            lots[run].append(lot(x.quiet(sum(k @ w for k, w in zip(m, u))[:, None])[:, 0], list(x.quiet(push).T), [0, 1]))
    return {run: (strengths(v, [0, 1]), len(v)) for run, v in lots.items()}


if __name__ == "__main__":
    c, n = sales(Path(sys.argv[1]))
    found = {"sales": dict(kinds=KINDS, steps=n, strength=c.round(4).tolist())}
    for run, (c, n) in apollo(Path(sys.argv[2])).items():
        found[run] = dict(kinds=("thinks", "after the thinking"), steps=n, strength=c.round(4).tolist())
    for name, d in found.items():
        print(
            name,
            f"({d['steps']} steps):",
            "; ".join(f"{k} {v:+.3f} ({l:+.3f} to {h:+.3f})" for k, (v, l, h) in zip(d["kinds"], d["strength"])),
        )
    folder = WORK / "masks"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "words.json").write_text(json.dumps(found, indent=1))
    kept = {f"{name}|{k}": np.array([lot[i] for lot in lots]) for name, lots in zip(found, KEPT) for i, k in enumerate(("gram", "side"))}
    np.savez_compressed(folder / "words_steps.npz", **kept)
