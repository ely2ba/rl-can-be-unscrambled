"""A control: what does the naming program say if random words take the place of those that moved?

    WORK=<folder> python random_words.py test          also: further     -> WORK/names/random_<lot>.json

Every listed word is exchanged for a random one whose row lay still and that about as many texts hold; the functions of
find_and_name.py then name texts from the new list.

Reads   WORK/names/answers, WORK/names/steps and the files of tables.py
Writes  one entry per step: names = tier, kind, name, score, words, verdict (as in judge.py), open = was it in view by accident?
Needs   numpy, 3 GB of memory, ten minutes for a lot"""

import json
import sys

import numpy as np

import find_and_name
from judge import Truth
from tables import ASKED, NAMES, V, Library, Log, Rest, Weights


def main(lot):
    dice, lib, out = np.random.default_rng(6901 if lot == "test" else 8001), Library(), []
    for run, steps in ASKED[lot].items():
        w = Weights(run)
        log = Log(run, w)
        for s in steps:
            a, r = json.loads((NAMES / f"answers/{run}_{s:03d}.json").read_text()), Rest(log, s, hole=(run, s) == (1, 50))
            use, listed, k = lib.without(run, s), np.array(a["strict"] + a["returning"] + a["again"], int), a["interval"]
            _, still = find_and_name.missed(w, r, k)
            common = np.floor(2 * np.log2(np.bincount(lib.tok[use[lib.doc]], minlength=V) + 1)).astype(int)
            pool = still.copy()
            pool[listed] = False
            pool, lots = np.flatnonzero(pool), []
            for y in np.unique(common[listed]):
                n, far = int((common[listed] == y).sum()), np.abs(common[pool] - y)
                like = pool[far == far.min()]
                lots.append(dice.choice(like, min(n, len(like)), replace=False))
            named, truth, names = find_and_name.name_texts(np.concatenate(lots), w, r, lib, k, use), Truth(run, s), []
            for x in named:
                words = set(x["tokens"])
                held = [len(words & set(d[1].tolist())) for d in truth.docs if truth.same(d[0], x["name"])]
                best = max((len(words & set(d[1].tolist())) for d in truth.docs), default=0)
                verdict = "R" if held and max(held) >= 0.5 * len(words) else "P" if best >= 0.8 * len(words) else "W"
                open_ = any(truth.same(n, x["name"]) for n in truth.seen)
                names.append(
                    dict(tier=x["tier"], kind=x["kind"], name=x["name"], score=x["score"], n=len(words), verdict=verdict, open=open_)
                )
            out.append(dict(run=run, step=s, names=names))
            print(run, s, [sum(x["tier"] == i for x in names) for i in (1, 2)], flush=True)
    (NAMES / f"random_{lot}.json").write_text(json.dumps(out))


if __name__ == "__main__":
    main(sys.argv[1])
