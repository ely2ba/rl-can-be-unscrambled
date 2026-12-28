"""Which responses prove by single words that they were trained on, or that they were not?

    WORK=<folder> python proof.py 9 19 29 ... 179

The rows of the input embedding get a push from every token with loss that comes behind the word. So a row that stood still between two
checkpoints proves that no response with this word in view was trained on in these ten steps. A row that began to move, and whose word
one single response had in view, proves that this response was trained on. Words that stand only among the last 40 places before the end
do not count: the closing call is nearly certain and gives no push that 16 bits can hold.

Reads  WORK/repair32/blk/ (walk.py), emb_*.npz (tables.py), map.json (sched.py)
Writes WORK/repair32/final_<checkpoint>.npz, one entry for every response of the ten steps: num, block, status, overflow, task (as in
       walk.py), still = words in view whose row stood still, still_late = the same among the last 40 places, moved = words of its own
       whose row began to move, lone_still = words of its own whose row stood still. Seconds for a checkpoint."""

import glob
import sys

import numpy as np
from common import V, W, block
from sched import MAIN, blocks_of

LATE = 40


def views(b):
    """for every response of a block: words in view, and those that stand only near the end"""
    out, nums = [], []
    for f in sorted(glob.glob(f"{W}blk/{b:03d}_*.npz")):
        p = dict(np.load(f))
        spans = list(zip(p["view_off"][:-1], p["view_off"][1:]))
        L = np.diff(p["view_off"])
        allv = np.concatenate([np.cumsum(p["view"][a:c].astype(np.int64)) for a, c in spans]) if len(L) else np.zeros(0, int)
        who = np.repeat(np.arange(len(L)), L)
        n = np.bincount(allv, minlength=V)
        r = np.flatnonzero(n[allv] <= 16)
        place = np.full(len(allv), -1)
        place[r] = p["rare_first"]
        end = (p["prompt"] + p["last"])[who]
        late = (place >= 0) & (place >= end - LATE)
        for i, (a, c) in enumerate(spans):
            out.append((allv[a:c][~late[a:c]], allv[a:c][late[a:c]]))
            nums.append(int(p["num"][i]))
    return nums, out


def run(s, blocks):
    E = np.load(W + f"emb_{s}.npz")["n"]
    before = np.load(W + f"emb_{s - 10}.npz")["n"] if s > 9 else np.zeros(V, int)
    still = E == 0
    new = (E > 0) & (before == 0)
    H = {k: [] for k in ("num", "block", "status", "overflow", "task")}
    vw = []
    for b in blocks:
        q = block(b)
        nums, v = views(b)
        assert nums == q["num"].tolist()
        q["block"] = np.full(len(nums), b)
        vw += v
        for k in H:
            H[k].append(q[k])
    H = {k: np.concatenate(v) for k, v in H.items()}
    n = len(vw)
    uses, own = np.zeros(V, int), np.full(V, -1)
    for i, (v, l) in enumerate(vw):
        uses[v] += 1
        uses[l] += 1
        own[v] = i
        own[l] = i
    out = dict(still=np.array([int(still[v].sum()) for v, l in vw]), still_late=np.array([int(still[l].sum()) for v, l in vw]))
    out["moved"] = np.bincount(own[new & (uses == 1)], minlength=n)
    out["lone_still"] = np.bincount(own[still & (uses == 1)], minlength=n)
    nobody = int((new & (uses == 0)).sum())  # rows that began to move although no response had their word in view
    return H | out, nobody


if __name__ == "__main__":
    for s in map(int, sys.argv[1:]):
        r, nobody = run(s, [b for t in range(max(s - 9, 0), s + 1) if t in MAIN for b in blocks_of(t)])
        np.savez(W + f"final_{s}.npz", **r)
        done, no, yes = r["status"] == 0, r["still"] > 0, r["moved"] > 0
        print(f"checkpoint {s}: new rows without a response that explains them {nobody};", end=" ")
        for name, q in (("completed", done), ("cut off", ~done)):
            print(f"{name} {q.sum()}: not trained {(q & no).sum()}, trained {(q & yes).sum()}, both {(q & no & yes).sum()};", end=" ")
        print(flush=True)
