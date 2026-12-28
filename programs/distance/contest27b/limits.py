"""Contest-27B: the smallest hidden reward that can be found, for every chain of checkpoints, and what the formula of Appendix A.5 needs.

    WORK=<folder> python limits.py <folder of engine.py>

The limit is the 99% quantile of the false weights of words that nobody rewarded, plus half the distance between their 10% and 90% quantiles
(made by collect.py). The formula foretells it from two numbers that need no hidden reward: z, how clearly the known reward shows, and
ratio, how much more the reward varies inside the prompts than the word does.

reads   WORK/contest27b/chains.json, chains_words.npz (collect.py), <folder of engine.py>/<run>.npz
writes  WORK/limits/contest27b.json: for every chain the run, last step H, distance k, changes M, responses between two checkpoints n, z of
        the reward, and for common words (in 20 to 80% of the responses) and rare ones (5 to 20%) sd, limit and ratio R. Seconds."""

import json
import os
import sys
from pathlib import Path

import numpy as np

WORK = Path(os.environ.get("WORK", "work"))
TRUE = {"rl": 2, "rl75c": 1, "rl32": 3, "rl32f": 3, "rl32n": 0}  # the rule that each set of runs was trained with (rules.py)
FIELDS = ("chains", "rows", "yy", "A", "s", "group", "prop_share")


def strength(run, chain, rule):
    """how strongly the reward pushes, and how strongly each word would if it were rewarded, over all changes of the chain"""
    J = np.flatnonzero(run["rows"][:, 0] == list(run["chains"]).index(chain))
    q = (1 / run["rows"][J, 6]) ** 2 * 5120 / run["yy"][J, 0]
    return float((q * run["A"][J][:, rule, rule]).sum()), np.tensordot(q, run["s"][J].astype(float), 1)


def of_words(weight, error, reward, word, stored):
    ok = np.isfinite(weight) & np.isfinite(error)
    return dict(
        sd=float(np.sqrt(np.mean(weight[ok] ** 2))),
        R=float(np.median(np.sqrt(reward / np.maximum(word[ok], 1e-30)))),
        limit=stored["limit"] if stored else None,
    )


def main(folder):
    with np.load(WORK / "contest27b/chains_words.npz", allow_pickle=False) as z:
        W, place = z["W"], {pair: i for i, pair in enumerate(zip(z["run"].tolist(), z["chain"].tolist()))}
    out, name, run = [], None, None
    for d in json.loads((WORK / "contest27b/chains.json").read_text()):
        if d["run"] != name:
            name = d["run"]
            with np.load(folder / f"{name}.npz", allow_pickle=False) as z:
                run = {k: z[k] for k in FIELDS}
        chain, first, last = "-".join(map(str, d["chain"])), d["chain"][0], d["chain"][-1]
        reward, word = strength(run, chain, TRUE[d["set"]])
        share = run["prop_share"][run["group"] == 0]
        row = dict(
            run=name, set=d["set"], H=d["H"], k=d["k"], M=d["stretches"], n=256 * (last - first) / d["stretches"], zpay=d["own"]["zpay"]
        )
        weight, error = W[place[name, chain]][0][0], W[place[name, chain]][1][0]  # words in prompts that are trained on anyway
        for kind, which in (("common", (share > 0.2) & (share < 0.8)), ("rare", (share > 0.05) & (share <= 0.2))):
            stored = d["own"]["words"]["live"][kind]
            row[f"live_{kind}"] = of_words(weight[which], error[which], reward, word[0][: len(share)][which], stored)
        out.append(row)
    (WORK / "limits").mkdir(parents=True, exist_ok=True)
    (WORK / "limits/contest27b.json").write_text(json.dumps(out))
    print(len(out), "chains")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
