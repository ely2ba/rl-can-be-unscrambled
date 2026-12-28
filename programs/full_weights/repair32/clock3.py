"""How many updates before a checkpoint did the trainer read a response? This shows that a step has 8 updates of 64 responses, in the
order of the running number.

Words whose row began to move in an interval, and that one single prompt (of all that were trained on, or may have been) had in view, in
this interval and in the next one. Their row gets one push; Adam delivers it bit by bit. Share = numbers that moved until the checkpoint,
divided by these and those that moved in the next interval. A momentum of 0.9 foretells 1 - 0.9^(k + 1), if k updates lie between.

Reads  WORK/repair32/blk/, emb_*.npz, sched.npz, fate.npz
Writes WORK/repair32/clock.npy, one row for every such word: checkpoint, prompt, update, k, numbers moved until the checkpoint, in the next
       interval, token. Prints the measured and the foretold share for every k. About two minutes."""

import numpy as np
from common import SAVES, SWAP, V, W, block, task_of
from proof import views
from sched import blocks_of

Z = np.load(W + "sched.npz")
used, upd = Z["used"], Z["upd"]
fz = np.load(W + "fate.npz")
FATE = dict(zip(fz["task"].tolist(), fz["fate"].tolist()))
rows = []
for s in SAVES[:-1]:
    E = np.load(W + f"emb_{s}.npz")["n"].astype(float)
    N = np.load(W + f"emb_{s + 10}.npz")["n"].astype(float)
    P = np.load(W + f"emb_{s - 10}.npz")["n"] if s > 9 else np.zeros(V)
    cand, own, later = np.zeros(V, int), np.full(V, -1), np.zeros(V, bool)
    for t in range(max(s - 9, 1), min(s + 11, 180)):
        for b in blocks_of(t):
            q = block(b, noview=True)
            nums, vw = views(b)
            tk = task_of(nums)
            for i, (v, l) in enumerate(vw):
                if q["status"][i] or not used[nums[i]] or FATE.get(int(tk[i]), 0) == 2:
                    continue
                w = np.concatenate([v, l])
                if t > s:
                    later[w] = True
                else:
                    cand[w[own[w] != tk[i]]] += 1
                    own[w] = tk[i]
    lone = (cand == 1) & (P == 0) & (E > 0) & ~later
    for w in np.flatnonzero(lone):
        u = upd[own[w] * 8] if own[w] * 8 not in SWAP else upd[own[w] * 8 + 1]
        rows.append((s, own[w], u, s * 8 + 7 - u, E[w], N[w], w))
r = np.array(rows)
np.save(W + "clock.npy", r)
print(len(r), "words of", len(np.unique(r[:, 1])), "prompts")
share, k = r[:, 4] / (r[:, 4] + r[:, 5]), r[:, 3]
print("k updates before the checkpoint: words, median share measured / foretold")
for x in range(40):
    q = k == x
    if q.sum() >= 5:
        print(f"{x}: {q.sum()} words, {np.median(share[q]):.2f} / {1 - 0.9 ** (x + 1):.2f}")
print("steps before the checkpoint:", " ".join(f"{x}:{np.median(share[k // 8 == x]):.3f}" for x in range(10)))
