"""Repair-30B, first run: the public log and the changes of two matrices, in the small form that repair.py needs.

    WORK=<folder> python repair30b.py log 8-200               steps of the log; one that is not public is named and left out (step 50)
    WORK=<folder> python repair30b.py weights 0 10 20 ... 200     the changes between neighbouring checkpoints; 0 = the start model

reads   ftajwar/uniagent-qwen3-30b-a3b-r2e-rollouts (300 MB a step) and the checkpoints (0.6 GB a matrix), by HTTPS;
        ../../full_weights/full_pins.json (revisions of the checkpoints), full_direction.npy (the fixed direction)
writes  WORK/game/raw/repair30b/
        step_<k>.npz      own words: a, w, n, d = response, token, how often, sum of 1 - p; grp = prompt, score, nown = trained tokens.
                          Words in view: c = how many responses had a token in view before their last trained place, who = the last of
                          them, gmin, gmax = smallest and largest number of their prompts
        in_<a>_<b>.npy    how many of the 2,048 numbers of every row of the input embedding differ between the checkpoints a and b
        out_<a>_<b>.npz   y = change of every row of the output matrix along the fixed direction, size = its length
needs   numpy, pyarrow; 2 GB of memory"""

import io
import json
import sys
import urllib.error

import numpy as np
from net import HUB, bf, get, matrix
from places import RAW, ROOT

V, WIDE, BLOCK, OUT, FULL = 151936, 2048, 8192, RAW / "repair30b", ROOT / "programs/full_weights"
LOG = "datasets/ftajwar/uniagent-qwen3-30b-a3b-r2e-rollouts/resolve/85924b2b30fd6b62c9d33adf02fcc9cff1682087"
START = "Qwen/Qwen3-30B-A3B-Instruct-2507", "0d7cf23991f47feeb3a57ecb4c9cee8ea4a17bfe"
COLUMNS = ["group_uid", "step", "score", "prompt_token_ids", "response_token_ids", "response_loss_mask", "rollout_log_probs"]


def step(k):
    import pyarrow.parquet as pq

    try:
        t = pq.ParquetFile(io.BytesIO(get(f"{HUB}{LOG}/data/step_{k:05d}.parquet"))).read(COLUMNS)
    except urllib.error.HTTPError as e:
        return f"not in the public log ({e.code})"
    assert set(t["step"].to_pylist()) == {k}
    flat = lambda c: (lambda x: (x.offsets.to_numpy(), x.values.to_numpy(zero_copy_only=False)))(t[c].combine_chunks())
    (po, pt), (ro, rt), (mo, loss), (lo, lp) = (flat(c) for c in COLUMNS[3:])
    assert (ro == mo).all() and (ro == lo).all() and ro[0] == 0 and po[0] == 0
    names, seen = t["group_uid"].to_pylist(), {}
    grp, many, length = np.array([seen.setdefault(x, len(seen)) for x in names], np.int16), len(names), np.diff(ro)
    # own words
    a, own = np.repeat(np.arange(many), length), loss == 1
    key, push = a[own].astype(np.int64) * V + rt[own], -np.expm1(lp[own].astype(np.float64))
    o = np.argsort(key, kind="stable")
    key = key[o]
    first = np.flatnonzero(np.r_[True, key[1:] != key[:-1]])
    n, kinds, d = np.diff(np.r_[first, len(key)]), key[first], np.add.reduceat(push[o], first)
    # words in view
    g = np.unique(np.array(names), return_inverse=True)[1]
    c, who, gmin, gmax = np.zeros(V, np.int16), np.full(V, -1, np.int16), np.full(V, 999, np.int16), np.full(V, -1, np.int16)
    for i in range(many):
        q = np.flatnonzero(loss[ro[i] : ro[i + 1]] > 0)
        end = int(q[-1]) if len(q) else 0
        w = np.unique(np.r_[pt[po[i] : po[i + 1]], rt[ro[i] : ro[i] + end]])
        c[w] += 1
        who[w] = i
        gmin[w], gmax[w] = np.minimum(gmin[w], g[i]), np.maximum(gmax[w], g[i])
    np.savez_compressed(
        OUT / f"step_{k:03d}.npz",
        **dict(grp=grp, score=np.array(t["score"].to_pylist(), np.float32), nown=np.bincount(a[own], minlength=many).astype(np.int32)),
        **dict(a=(kinds // V).astype(np.uint16), w=(kinds % V).astype(np.int32), n=n.astype(np.uint16), d=d.astype(np.float32)),
        **dict(c=c, who=who, gmin=gmin, gmax=gmax, g=g.astype(np.int16)),
    )
    return f"{many} responses, {len(seen)} prompts"


def place(save, name):
    repo = f"ftajwar/step_{save}_uniagent"
    pins = json.loads((FULL / "full_pins.json").read_text())
    return matrix(repo, name, pins[repo]) if save else matrix(START[0], name, START[1])


def weights(saves):
    """one matrix of all checkpoints side by side, block of rows by block of rows: nothing large is kept"""
    axis = np.load(FULL / "full_direction.npy")
    for kind, name in (("in", "model.embed_tokens.weight"), ("out", "lm_head.weight")):
        flows = []
        for s in saves:
            flow, shape = place(s, name)
            assert shape == [V, WIDE], shape
            flows.append(flow)
        n, y, size = (np.zeros((len(saves) - 1, V), t) for t in (np.int16, np.float32, np.float32))
        for i in range(0, V, BLOCK):
            j, old = min(V, i + BLOCK), None
            for k, flow in enumerate(flows):
                x = np.frombuffer(flow.exactly((j - i) * WIDE * 2), np.uint16).reshape(j - i, WIDE)
                if k and kind == "in":
                    n[k - 1, i:j] = (x != old).sum(1)
                elif k:
                    d = bf(x) - bf(old)
                    y[k - 1, i:j], size[k - 1, i:j] = d @ axis, np.linalg.norm(d, axis=1)
                old = x
        for k, (a, b) in enumerate(zip(saves, saves[1:])):
            if kind == "in":
                np.save(OUT / f"in_{a}_{b}.npy", n[k])
            else:
                np.savez(OUT / f"out_{a}_{b}.npz", y=y[k], size=size[k])


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    if sys.argv[1] == "log":
        first, last = (int(x) for x in sys.argv[2].split("-"))
        for k in range(first, last + 1):
            print("step", k, step(k), flush=True)
    else:
        weights([int(x) for x in sys.argv[2:]])
