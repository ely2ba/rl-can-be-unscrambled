"""For every response of the log: its training step, whether that step used it, and in which update.

The trainer needs 64 complete prompts for a step. If a step had two blocks, it took the first 64 prompts that were finished, by the clock
of their files; the others were thrown away. Inside a step there are 8 updates of 8 prompts each, in the order of the running number
(clock3.py shows it from the checkpoints).

Reads  WORK/repair32/blk/ (walk.py), map.json (sched.py)
Writes WORK/repair32/sched.npz, one entry for every running number 0 to 104,447: step, used, upd (8 x step + update), cutoff, there
       (is in the log), name (of the task), mtime. About a minute."""

import numpy as np
from common import W, block
from sched import MAIN, blocks_of

N = 204 * 512
step, upd = np.full(N, -1), np.full(N, -1)
used, cutoff, there = (np.zeros(N, bool) for _ in range(3))
name = np.empty(N, dtype="U40")
mt = np.zeros(N, np.int64)
info = {}
for s in sorted(MAIN):
    bl = blocks_of(s)
    for b in bl:
        q = block(b)
        if q is None:
            continue
        n = q["num"]
        step[n], there[n], cutoff[n], name[n], mt[n] = s, True, q["status"] != 0, q["task"], q["mtime"]
    ids = np.unique(np.concatenate([np.arange(b * 512, b * 512 + 512) // 8 for b in bl]))
    full = [t for t in ids if there[t * 8 : t * 8 + 8].all()]
    same = [len(set(name[t * 8 : t * 8 + 8])) == 1 for t in full]
    if not all(same):
        print("step", s, "places that are not one task:", len(same) - sum(same))
    if len(full) >= 64 and len(bl) > 1:
        f = np.array([mt[t * 8 : t * 8 + 8].max() for t in full])
        o = np.argsort(f, kind="stable")
        take = sorted(np.array(full)[o[:64]])
        info[s] = (len(full), int((f == f[o[63]]).sum()))
    else:
        take = full[:64]
    for k, t in enumerate(take):
        used[t * 8 : t * 8 + 8] = True
        upd[t * 8 : t * 8 + 8] = s * 8 + k // 8
np.savez_compressed(W + "sched.npz", step=step, used=used, upd=upd, cutoff=cutoff, there=there, name=name, mtime=mt)
print("responses in the log", there.sum(), "used", used.sum(), "cut off among the used", (used & cutoff).sum())
print("steps with fewer prompts:", {s: int(used[step == s].sum() // 8) for s in sorted(MAIN) if used[step == s].sum() != 512})
print("steps with two blocks: complete prompts, prompts that finished in the very second of the cut", info)
