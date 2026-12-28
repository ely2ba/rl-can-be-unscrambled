"""Prompt by prompt: were its responses trained on, not trained on, or can it not be told? From the input embedding alone.

Uses what proof.py showed: responses that were cut off and prompts that were thrown away are never trained on, and the completed
responses to a prompt share one fate (all of them, or none if all eight scored the same).
Not trained: a completed response had a word in view whose row stood still in these ten steps. Trained: a row began to move, and of all
prompts that are still possible only this one had its word in view.

Reads  WORK/repair32/blk/, emb_*.npz, sched.npz (used.py), map.json
Writes WORK/repair32/fate.npz: task = number of the prompt, fate = 0 open, 1 trained, 2 not trained. About two minutes."""

import numpy as np
from common import SAVES, V, W, block, task_of
from proof import views
from sched import blocks_of

Z = np.load(W + "sched.npz")
used, step = Z["used"], Z["step"]
total, tasks, fates = np.zeros(4, int), [], []
for s in SAVES:
    E = np.load(W + f"emb_{s}.npz")["n"]
    before = np.load(W + f"emb_{s - 10}.npz")["n"] if s > 9 else np.zeros(V, int)
    still = E == 0
    new = (E > 0) & (before == 0)
    seen = {}  # prompt -> what its completed responses had in view
    for t in range(max(s - 9, 1), s + 1):
        for b in blocks_of(t):
            q = block(b, noview=True)
            nums, vw = views(b)
            tk = task_of(nums)
            for i, pair in enumerate(vw):
                if q["status"][i] == 0 and used[nums[i]]:
                    seen.setdefault(tk[i], []).append(pair)
    fate, words = {}, {}
    for t, L in seen.items():
        v = np.unique(np.concatenate([a for a, _ in L]))
        words[t] = np.unique(np.concatenate([np.concatenate([a, b]) for a, b in L]))
        fate[t] = 2 if still[v].any() else 0
    cand, last = np.zeros(V, int), np.full(V, -1)
    for t in seen:
        if fate[t] == 0:
            cand[words[t]] += 1
            last[words[t]] = t
    for w in np.flatnonzero(new & (cand == 1)):
        fate[last[w]] = 1
    c = np.bincount(list(fate.values()), minlength=3)
    many = len(np.unique(np.flatnonzero(used & (step >= max(s - 9, 1)) & (step <= s)) // 8))
    print(f"checkpoint {s}: {many} prompts used, {many - len(seen)} without a completed response;", end=" ")
    print(f"trained {c[1]}, not trained {c[2]}, open {c[0]};", end=" ")
    print("new rows that no possible prompt explains:", int((new & (cand == 0)).sum()), flush=True)
    total += np.array([c[1], c[2], c[0], many - len(seen)])
    tasks += list(fate)
    fates += list(fate.values())
print("all: trained, not trained, open, no completed response", total)
np.savez(W + "fate.npz", task=np.array(tasks), fate=np.array(fates))
