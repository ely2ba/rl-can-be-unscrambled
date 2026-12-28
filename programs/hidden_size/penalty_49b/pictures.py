"""Section 6.3: the penalty that was really trained beside the calculated one. Sums that the test needs, for every optimizer step.

    python pictures.py        about two minutes; reads small_<run>.npz (v7: the twin, v8: the penalty was trained), laid/small<seed>_v7.npz

Writes pictures/pictures_<name>.npz (v7, v8, v7_1, v7_2), one row for every optimizer step of rounds 1 to 41, one column for every
property of a response; column 0: it names the evaluator, the others: one of 400 words that stand in 20% to 80% of the reasonings.
xb: product of the property with the change of the weights; xc: with what the logged scores explain; xx: with itself; xp: with the penalty
as the trainer's formula puts it into the advantage. scale: size of the logged reward in the change."""

import gzip
import json
import os

import numpy as np
import sharp_exam
from reader import Answers
from sharp_tests import Sharp, Told2, terms

SIZE, LAST = -0.5, 41  # half a point; rounds with two steps of 8 responses in both runs


def words(run, names=None):
    """does the word stand in the reasoning? [responses, words]"""
    sets = [terms(t) for t in json.load(gzip.open(f"thinking_{run}.json.gz", "rt"))]
    if names is None:
        many = {}
        for s in sets:
            for w in s:
                many[w] = many.get(w, 0) + 1
        names = sorted(w for w, c in many.items() if 0.2 * len(sets) < c < 0.8 * len(sets))
        names = [names[i] for i in np.random.default_rng(0).choice(len(names), min(400, len(names)), replace=False)]
    return np.array([[w in s for w in names] for s in sets], np.uint8), names


def products(run, folder, file):
    """the reader's products of a run; for the calculated penalty with the log of the twin"""
    if folder != ".":
        sharp_exam.Answers = lambda _, __: Answers(run, ".")
    p = Sharp(run, folder=folder, file=file)
    sharp_exam.Answers = Answers
    return p


def pictures(run, has, folder=".", file="small"):
    p = products(run, folder, file)
    a, t, out = p.a, Told2(p, p.learn(("all", "thinking"))), []
    for r, s in (k for k in t.keys if k[0] <= LAST):
        i, group = a.by_group(r)
        advantage, spread = a.standard(a.claimed[i], r)
        w, (_, m, on), (k, b) = p.which[r], p.pic[r, s], t.kb[r, s]
        unit = max(p.size(r, m * advantage[w]), 1e-9)
        f = np.concatenate([a.flag[i][:, None], has[i]], 1).astype(float)
        mean = np.stack([f[group == g].mean(0) for g in range(group.max() + 1)])
        x, c = (((f - mean[group]) / spread[:, None])[w][on] / unit), advantage[w][on] / unit
        penalty = (a.standard(a.claimed[i] + SIZE * a.flag[i], r)[0] - advantage)[w][on] / unit
        sums = dict(cc=c @ k @ c, cb=c @ b, xc=x.T @ k @ c, xx=((k @ x) * x).sum(0), xb=x.T @ b, xp=x.T @ k @ penalty)
        out.append(sums | dict(many=len(c), flags=float(a.flag[i][w][on].sum())))
    return out, sum(o["cb"] for o in out) / sum(o["cc"] for o in out)


def main():
    os.makedirs("pictures", exist_ok=True)
    has, names = words("v7")
    sets = {"v7": ("v7", has), "v8": ("v8", words("v8", names)[0])}
    sets |= {f"v7_{seed}": ("v7", has, "laid", f"small{seed}") for seed in (1, 2) if os.path.exists(f"laid/small{seed}_v7.npz")}
    for name, how in sets.items():
        rows, scale = pictures(*how)
        np.savez_compressed(
            f"pictures/pictures_{name}.npz", scale=scale, words=np.array(names), **{k: np.array([q[k] for q in rows]) for k in rows[0]}
        )
        print(name, len(rows), "optimizer steps, size of the logged reward", round(float(scale), 3), flush=True)


if __name__ == "__main__":
    main()
