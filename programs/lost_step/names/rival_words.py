"""The best program without the weights on rare words: 6,629 of 20,447 (the weights: 20,381).

    WORK=<folder> python rival_words.py        WORK/names/word_rival.npz

It works out the questions of the hidden step like ../rival_questions.py and names the rare words that trained answers to them had in view
most often elsewhere, as many per step as the weights named. Rare: in view in fewer than 5% of the other steps of the run.

Reads   WORK/library (from_public_files/library.py), WORK/names/answers (find_and_name.py), data/lost_step
Writes  step = number of the step in the order of tables.ASKED, word = the named words
Needs   numpy, 2 GB of memory, five minutes"""

import json
import sys
from pathlib import Path

import numpy as np

from tables import ASKED, LAST, NAMES, RUN, WORK, V

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from make_data import pairs_in_view  # noqa: E402
from rival_questions import Rival  # noqa: E402


def main():
    rival, kept = Rival(), np.load(WORK / "library/keep.npy")[:V]
    f, view, pairs = rival.files, np.zeros((rival.n, V), bool), ([], [], [])
    for r, last in LAST.items():
        for s in range(1, last + 1):
            if (r, s) in f.at:
                with np.load(WORK / f"library/{RUN[r]}_{s:03d}.npz") as z:
                    word, response = pairs_in_view({k: z[k] for k in z.files})
                i = f.at[r, s]
                view[i, word] = True
                for store, x in zip(pairs, (rival.question[i][response], word, np.full(len(word), i, np.int16))):
                    store.append(x)
    view &= kept
    question, word, step = map(np.concatenate, pairs)
    order = np.argsort(question, kind="stable")
    at = np.searchsorted(question[order], np.arange(rival.nq + 1))
    number, chosen, right, total = [], [], 0, 0
    for k, (r, s) in enumerate((r, s) for lot in ASKED.values() for r in lot for s in lot[r]):
        i, a = f.at[r, s], json.loads((NAMES / f"answers/{r}_{s:03d}.json").read_text())
        mine = np.flatnonzero((f.run == r) & (np.arange(rival.n) != i))
        share, listed = view[mine].mean(0), np.unique(a["strict"] + a["returning"] + a["again"]).astype(int)
        listed = listed[kept[listed]]
        n, score = int((share[listed] < 0.05).sum()), np.zeros(V)
        weight, rule = np.where(f.run == r, 1.0, 0.5) * (np.arange(rival.n) != i), rival.rule[r]
        mean = rule[mine][rival.many[mine] > 0].mean()
        for q, p in rival.chances(r, s).items():
            rows = order[at[q] : at[q + 1]]
            rows = rows[step[rows] != i]
            if p >= 0.01 and len(rows):
                asked = (rival.many[:, q] > 0) * weight
                expected = ((rule[:, q] * asked).sum() + 0.5 * mean) / (asked.sum() + 0.5)
                w, times = np.unique(word[rows], return_counts=True)
                score[w] += p * expected * times / (int((rival.learned[:, q] * (np.arange(rival.n) != i)).sum()) + 1)
        best = np.argsort(-np.where((share < 0.05) & kept, score + 1e-6 * share, 0), kind="stable")[:n]
        number.append(np.full(n, k))
        chosen.append(best)
        right, total = right + int(view[i, best].sum()), total + n
        print(RUN[r], s, "so far", right, "of", total, flush=True)
    np.savez_compressed(NAMES / "word_rival.npz", step=np.concatenate(number), word=np.concatenate(chosen))


if __name__ == "__main__":
    main()
