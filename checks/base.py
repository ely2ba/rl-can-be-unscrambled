"""Shared by all checks: where the files lie, how a line of the sheet is written, and the one
definition of accuracy that the paper uses everywhere."""

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA, EXPERIMENTS = ROOT / "data", ROOT / "experiments"


def npz(path):
    """all arrays of an .npz file as a dictionary (nothing is unpickled)"""
    with np.load(path, allow_pickle=False) as z:
        return {name: z[name] for name in z.files}


def js(path):
    return json.loads(Path(path).read_text())


def percent(share, digits=1):
    return f"{100 * share:.{digits}f}%"


def count(n):
    """1234567 -> '1,234,567', as the paper writes numbers"""
    return f"{int(n):,}"


def pairs(reading, reward, prompt):
    """Accuracy as the paper defines it. Take all pairs of responses to the same prompt with different
    rewards: in how many has the better-rewarded one the larger reading? Ties count one half.
    -> (pairs named rightly, all pairs)"""
    reading, reward = np.asarray(reading, float), np.asarray(reward, float)
    right, total = 0.0, 0
    order = np.argsort(prompt, kind="stable")
    borders = np.flatnonzero(np.diff(np.asarray(prompt)[order])) + 1
    for group in np.split(order, borders):
        if len(group) > 1:
            better = reward[group][:, None] > reward[group][None]
            gap = reading[group][:, None] - reading[group][None]
            right += float(((gap > 0) + 0.5 * (gap == 0))[better].sum())
            total += int(better.sum())
    return right, total


class Sheet:
    """What the paper says beside what the data say.

    say = Sheet(...)
    say("6.5", "claims judged rightly", "48 of 48", f"{right} of {n}")

    paper    the number exactly as it is printed in the paper
    here     the number computed here, written in the same way and rounded to the same digits
    summary  True if `here` is only read from a stored result file and not recomputed from single
             responses, words or steps; the sheet then says so
    short    the place in the short version, if the number stands there, too"""

    def __init__(self, name, title, places):
        self.name, self.title, self.places, self.lines = name, title, places, []

    def __call__(self, where, what, paper, here, summary=False, short=""):
        same = _plain(paper) == _plain(here)
        self.lines.append(dict(where=where, short=short, what=what, paper=str(paper), here=str(here), same=same, summary=summary))
        return same


def _plain(text):
    return " ".join(str(text).replace("\u2212", "-").replace("\u2013", "-").split())
