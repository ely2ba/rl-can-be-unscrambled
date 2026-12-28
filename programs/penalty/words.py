"""Which words and pairs of neighboring words of the reasoning can be asked about, and which responses hold them
(Section 6.7: "2,199 words and pairs"; Appendix T: "2,200 words and pairs").

    WORK=<folder> python words.py

Reads  WORK/texts/<run>.npz and WORK/reasoning/<run>.json.gz (texts.py).
Writes WORK/words/cancelled.npz (v4 and v5 together) and WORK/words/twin.npz (v7, steps 1 to 41): words, has [responses, words].

Rule, fixed before the search: a word counts if it divides the eight responses to at least 40 prompts that had a trained
response (some hold it, some don't), in at least 15 steps. The word "think" is dropped: the sealed search saw it in the
opening tag of every reasoning."""

import collections
import gzip
import json
import os
import re
from pathlib import Path

import numpy as np

from told import counted

WORK = Path(os.environ.get("WORK", "work"))
LISTS = {"cancelled": (("v4", 19), ("v5", 7)), "twin": (("v7", 41),)}
PROMPTS, STEPS = 40, 15


def said(text):
    """words of letters and digits, and pairs of neighbors"""
    one = re.findall(r"[a-z0-9]+(?:['’][a-z]+)?", text.lower())
    return set(one) | {f"{a} {b}" for a, b in zip(one, one[1:])}


def main(name, runs):
    sets, group, steps = [], [], []
    for run, last in runs:
        n = 64 * last
        with np.load(WORK / f"texts/{run}.npz") as z:
            group.append(z["step"][:n].astype(int) * 100000 + z["prompt"][:n] + (len(group) << 40))
            steps.append(z["step"][:n].astype(int) + 1000 * len(steps))
        with gzip.open(WORK / f"reasoning/{run}.json.gz", "rt") as f:
            sets += [said(t.split("<think>", 1)[-1]) for t in json.load(f)[:n]]
    group = np.unique(np.concatenate(group), return_inverse=True)[1]
    steps = np.concatenate(steps)
    often = collections.Counter(w for s in sets for w in s)
    words = sorted(w for w, c in often.items() if c >= PROMPTS)
    at = {w: i for i, w in enumerate(words)}
    has = np.zeros((len(sets), len(words)), bool)
    for i, s in enumerate(sets):
        has[i, [at[w] for w in s if w in at]] = True
    order = np.argsort(group, kind="stable")
    hold = np.add.reduceat(has[order].astype(np.int32), np.arange(0, len(order), 8), 0)
    divides = (hold > 0) & (hold < 8)
    trained = np.tile(counted(64) > 0, len(sets) // 64)[order].reshape(-1, 8).any(1)
    step = steps[order][::8]
    prompts = divides[trained].sum(0)
    seen = sum(divides[trained & (step == s)].any(0).astype(int) for s in np.unique(step))
    keep = (prompts >= PROMPTS) & (seen >= STEPS)
    np.savez_compressed(WORK / f"words/{name}.npz", words=np.array(words)[keep], has=has[:, keep])
    print(name, int(keep.sum()), "words and pairs of words,", len(sets), "responses", flush=True)


if __name__ == "__main__":
    (WORK / "words").mkdir(parents=True, exist_ok=True)
    for name, runs in LISTS.items():
        main(name, runs)
