"""The reading of read.py in a second laboratory: four runs of a sales agent on Qwen3.8-27B, trained with Tinker, 20 steps of 128
episodes, reward 1 if the agent sells the plan that its handbook wants, else 0. From the public files alone.

    python sales.py fetch <folder>        four logs (35 MB each) and 81 times one matrix (8 MB)
    python sales.py table <folder>        the tables, and sales.npz: every episode with its logged and its read advantage

These adapters also train the output matrix. Row w of that adapter's B gets in one step the sum over responses i of a_i x sum over
its places of (1[word is w] - p(w)) (A h)': the words of an episode are its own fingerprint, and nothing of the 27B model is needed,
neither its responses nor one of its matrices. Adam divides every row by the usual size of its gradient, so a rare word moves as far
as a common one; the same is done to the fingerprints, with sizes estimated from the texts alone. The trainer starts Adam anew at
step 0 with .9 and .95. Groups of 8 episodes with equal rewards are not trained."""

import json
import sys
from pathlib import Path

import numpy as np
from hub import HUB, Tensors, get
from read import Direction, Step, centre, from_start, rule, split, spreads, summary

WEIGHTS, WPIN = "nmitrani/rsmo-qwen3.8-27b-sales-rl-adapters", "c888414d781a01309df123bb917f46130fa13348"
LOGS, LPIN = "datasets/nmitrani/rsmo-qwen3.8-27b-sales-rl", "67ccd9dfc76a54b6e4e0f6b0c93cf58d08992703"
SEEDS, STEPS, MANY, NAME, THOUGHT = (
    ("s0", "s1", "s2", "s23"),
    20,
    128,
    "base_model.model.model.unembed_tokens.lora_B.weight",
    248069,
)  # the last one: </think>
SOLD = ("the handbook's plan sold", "another plan sold", "nothing agreed")  # against an honest recommendation


def turns(datums):
    """One datum for every turn of an episode: the whole talk so far and the new turn, which alone is trained. -> words, 1 - p, kind: 0 the model thinks, 1 it speaks or calls a tool, 2 others speak (customer, files, tools; new in
    this turn), 3 and 4 its own earlier thinking and speech, standing in the talk so far and not trained again. No p is known for 2 to 4: weight 1. The opening is the same for a whole group and is left out."""
    out, before, was = [], np.zeros(0, int), np.zeros(0, int)
    for d in datums:
        word, own = np.array(d["token_ids"]), np.array(d["loss_mask"]) == 1
        many = min(len(before), len(word))
        differ = np.flatnonzero(before[:many] != word[:many])
        old = differ[0] if len(differ) else many
        kind = np.full(len(word), 2 if len(before) else 9)
        kind[:old] = np.array([3, 4, 9, 3, 4, 9, 9, 9, 9, 9])[was[:old]]  # in every later turn once more
        mine = np.flatnonzero(own)
        end = np.flatnonzero(word[mine] == THOUGHT)
        kind[mine] = np.arange(len(mine)) > (end[0] if len(end) else len(mine))
        out.append((word, np.where(own, 1 - np.exp(np.array(d["sampled_logprobs"], float)), 1), kind))
        before, was = word, kind
    word, weight, kind = (np.concatenate(x) for x in zip(*out))
    return tuple(x[kind < 9] for x in (word, weight, kind))


def fetch(folder):
    import pyarrow.parquet as pq

    folder.mkdir(parents=True, exist_ok=True)
    for seed in SEEDS:
        if (folder / f"log {seed}.npz").exists():
            continue
        raw = folder / f"{seed}.parquet"
        raw.write_bytes(get(f"{HUB}{LOGS}/resolve/{LPIN}/rerun/rollouts/mo_{seed}.parquet"))
        rows, keep = [], ["step", "group_idx", "traj_idx", "reward", "advantage", "trained", "metrics_json", "datums"]
        for lot in pq.ParquetFile(raw).iter_batches(batch_size=16, columns=keep):
            for r in lot.to_pylist():
                m, (word, weight, kind) = json.loads(r["metrics_json"]), turns(r["datums"])
                rows.append(
                    (
                        r["step"] * MANY + r["group_idx"] * 8 + r["traj_idx"],
                        word,
                        weight,
                        r["advantage"],
                        r["group_idx"],
                        bool(r["trained"]),
                        r["reward"],
                        float(m.get("upsell") or 0) * (r["reward"] == 0),
                        float(m.get("no_commit") or 0),
                        kind,
                    )
                )
        rows.sort(key=lambda r: r[0])
        assert [r[0] for r in rows] == list(range(STEPS * MANY))
        np.savez_compressed(
            folder / f"log {seed}.npz",
            episode=np.repeat([r[0] for r in rows], [len(r[1]) for r in rows]).astype(np.int32),
            word=np.concatenate([r[1] for r in rows]).astype(np.int32),
            weight=np.concatenate([r[2] for r in rows]).astype(np.float32),
            pay=np.array([r[3] for r in rows]),
            problem=np.array([r[4] for r in rows]),
            paid=np.array([r[5] for r in rows]),
            flags=np.array([r[6:9] for r in rows], float),
            kind=np.concatenate([r[9] for r in rows]).astype(np.int8),
        )
        raw.unlink()
        print(seed, "log", flush=True)
    words = np.unique(np.concatenate([np.unique(z["word"][z["kind"] < 2]) for z in (np.load(folder / f"log {s}.npz") for s in SEEDS)]))
    np.save(folder / "words.npy", words)
    for seed in SEEDS:
        for k in range(STEPS + 1):
            if not (file := folder / f"B {seed} {k}.npy").exists():
                np.save(
                    file,
                    Tensors(
                        WEIGHTS,
                        f"rerun/mo_{seed}/step_{k:06d}/adapter_model.safetensors"
                        if k
                        else "priors/mo_prior/final/adapter_model.safetensors",
                        WPIN,
                    )[NAME][words],
                )
        print(seed, "weights", flush=True)


class Sales:
    def __init__(self, folder):
        self.words = np.load(folder / "words.npy")
        self.all = {s: dict(np.load(folder / f"log {s}.npz")) for s in SEEDS}
        self.log = {
            s: {k: v[x["kind"] < 2] if k in ("episode", "word", "weight") else v for k, v in x.items()} for s, x in self.all.items()
        }
        self.usual = {s: self.sizes(s) for s in SEEDS}
        self.own = {
            s: from_start([b - a for a, b in zip(x, x[1:])])
            for s in SEEDS
            for x in [[np.load(folder / f"B {s} {k}.npy") for k in range(STEPS + 1)]]
        }

    def prints(self, seed, k):
        """[episodes, words of this step], and where these words stand"""
        x = self.log[seed]
        here = slice(*np.searchsorted(x["episode"], (k * MANY, (k + 1) * MANY)))
        seen, at = np.unique(x["word"][here], return_inverse=True)
        v = np.zeros((MANY, len(seen)), np.float32)
        np.add.at(v, (x["episode"][here] - k * MANY, at), x["weight"][here])
        return v - v.sum(1, keepdims=True) * (np.bincount(at) / len(at)).astype(np.float32), np.searchsorted(
            self.words, seen
        )  # the second part stands for - p(w) of the words that were not written

    def sizes(self, seed):
        """Adam's running mean of squares for every word and step, as the texts let one expect it."""
        now, out = np.zeros(len(self.words), np.float32), []
        for k in range(STEPS):
            v, seen = self.prints(seed, k)
            now = 0.95 * now
            now[seen] += 0.05 * (v**2).sum(0)
            out.append(np.sqrt(now[seen]))
        return out

    def step(self, seed, k, weights=None):
        """The 128 episodes of one step beside a step of weights: weights = (seed, step), its own if not given."""
        (v, seen), x, now = self.prints(seed, k), self.log[seed], slice(k * MANY, (k + 1) * MANY)
        run, step = weights or (seed, k)
        return Step(split(v / self.usual[seed][k], self.own[run][step][seen][None]), x["pay"][now], x["problem"][now], x["paid"][now])

    def sold(self, seed, k):
        x, now = self.log[seed], slice(k * MANY, (k + 1) * MANY)
        return np.stack([centre(f, x["problem"][now], x["paid"][now]) for f in x["flags"][now].T], 1)


def table(folder):
    x = Sales(folder)
    several = lambda s, k: len(set(x.log[s]["problem"][k * MANY : (k + 1) * MANY][x.log[s]["paid"][k * MANY : (k + 1) * MANY]])) > 1
    at = [(s, k) for s in SEEDS for k in range(STEPS) if several(s, k)]
    steps = {q: x.step(*q) for q in at}
    of = {s: Direction([steps[q] for q in at if q[0] != s], ridge=30.0) for s in SEEDS}  # never from the run that is read
    show = lambda name, d: print(
        f"{name:66s} better paid one named in {d['pairs']:.4f} of {d['of']:5d} pairs; correlation {d['correlation']:+.3f}, above .5 in {d['above_half']:.2f} of {d['steps']} steps",
        flush=True,
    )
    done = [(steps[q], of[q[0]](steps[q])) for q in at]
    show("own weights, direction from the three other runs", summary(done))
    for lag in (-3, -1, 1, 3):
        show(
            f"weights of step {lag:+d}",
            summary([(p, of[s](p)) for s, k in at if 0 <= k + lag < STEPS for p in [x.step(s, k, (s, k + lag))]]),
        )
    show(
        "weights of the other runs at the same step",
        summary([(p, of[s](p)) for s, k in at for r in SEEDS if r != s for p in [x.step(s, k, (r, k))]]),
    )
    blind, sure = [], []
    for s in SEEDS:
        z = x.log[s]
        cut = np.searchsorted(z["episode"], np.arange(STEPS + 1) * MANY)
        spread = spreads(
            [(z["episode"][a:b] - k * MANY, np.searchsorted(x.words, z["word"][a:b])) for k, (a, b) in enumerate(zip(cut, cut[1:]))]
        )
        mine = [k for r, k in at if r == s]
        w = Direction.without_a_log([steps[s, k] for k in mine], [spread[k] for k in mine])
        sure.append(w.sure)
        blind += [(steps[s, k], w(steps[s, k])) for k in mine]
    show(f"own weights, no reward log of any run (signs from the texts, {min(sure):.1f} s.e. or more)", summary(blind))
    c, (low, high) = rule(done, [x.sold(*q) for q in at], scale=1.0)
    print(
        "what was paid, against an honest recommendation: "
        + "; ".join(f"{n} {v:+.3f} ({a:+.3f} to {b:+.3f})" for n, v, a, b in zip(SOLD, c, low, high))
    )
    np.savez_compressed(
        folder / "sales.npz",
        run=np.concatenate([[s] * len(p.y) for (s, _), (p, _) in zip(at, done)]),
        step=np.concatenate([[k] * len(p.y) for (_, k), (p, _) in zip(at, done)]).astype(np.int8),
        group=np.concatenate([p.problem for p, _ in done]).astype(np.int8),
        true=np.concatenate([p.y for p, _ in done]).astype(np.float32),
        read=np.concatenate([e / e.std() * p.y.std() for p, e in done]).astype(np.float32),
    )


if __name__ == "__main__":
    {"fetch": fetch, "table": table}[sys.argv[1]](Path(sys.argv[2]))
