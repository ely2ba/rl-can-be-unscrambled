"""Words that one single response wrote: did their row of the output matrix sink, and had the response scored below average?

    WORK=<folder> python single_words.py        WORK/single_words.npy

Reads   WORK/full/log mean <step>.npz and change mean <step>.npz of the first Repair-30B run (programs/full_weights/full.py fetch WORK/full
        mean 10 200): what every trained response wrote, and how far every row of the output matrix moved
Writes  one line per word: checkpoint after its step, step, response (among those of prompts with different rewards), word, sum of 1 - p,
        reward minus the mean of its prompt, movement along the common direction in the interval of the step and in the next one,
        1 if the row moved farther in the next interval than 99% of the rows of words that nobody wrote
Needs   numpy, five minutes. Counted are words that no other response wrote in this interval and the next"""

import os
from pathlib import Path

import numpy as np

FULL, V, WORDS = Path(os.environ.get("WORK", "work")) / "full", 151936, 151643


def log(s):
    f = FULL / f"log mean {s}.npz"
    return dict(np.load(f)) if f.exists() else None


def written(z):
    if z is None:
        return np.zeros(V, bool)
    return (np.bincount(z["word"], z["push"], V) > 0) | (z["all0"] > 0) | (z["all8"] > 0)


def main():
    rows = []
    for k in range(20, 191, 10):
        logs = {s: log(s) for s in range(k - 9, k + 11)}
        here = {s: written(z) for s, z in logs.items()}
        many = np.sum(list(here.values()), 0)
        now, after = (dict(np.load(FULL / f"change mean {j}.npz")) for j in (k, k + 10))
        size = after["size"].astype(float)
        line = np.percentile(size[(many == 0) & (np.arange(V) < WORDS)], 99)
        for s in range(k - 9, k + 1):
            z = logs[s]
            if z is None or k == 50:  # the interval of the lost step
                continue
            once = np.bincount(z["word"], minlength=V) == 1
            alone = (many == 1) & here[s] & once & (z["all0"] == 0) & (z["all8"] == 0)
            q = alone[z["word"]]
            word, response, push = z["word"][q], z["answer"][q], z["push"][q]
            group, at = np.unique(z["group"], return_inverse=True)
            mean = np.bincount(at, z["score"]) / np.bincount(at)
            for w, i, p in zip(word, response, push):
                rows.append(
                    (
                        k,
                        s,
                        int(i),
                        int(w),
                        float(p),
                        float(z["score"][i] - mean[at[i]]),
                        float(now["y"][w]),
                        float(after["y"][w]),
                        size[w] > line,
                    )
                )
        print(k, len(rows), flush=True)
    np.save(FULL.parent / "single_words.npy", np.array(rows, float))


if __name__ == "__main__":
    main()
