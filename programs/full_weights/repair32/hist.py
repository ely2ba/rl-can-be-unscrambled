"""What the responses that may have been trained on pushed, word by word and step by step. It gives the usual size of the gradient of a
row, by which Adam divides. (Without the rewards: every push counts as if its reward were 1.)

Reads  WORK/repair32/blk/, sched.npz, fate.npz
Writes WORK/repair32/hist.npz: sq = sum of the squared pushes, lin = sum of the pushes, both 180 steps x 151,936 words. Half a minute, 0.3 GB."""

import numpy as np
from common import V, W, answers, task_of
from sched import blocks_of

Z = np.load(W + "sched.npz")
used = Z["used"]
fz = np.load(W + "fate.npz")
fate = dict(zip(fz["task"].tolist(), fz["fate"].tolist()))
sq, lin = np.zeros((180, V), np.float32), np.zeros((180, V), np.float32)
for t in range(1, 180):
    H, who, word, push, _, _ = answers(blocks_of(t), noview=True)
    ok = (H["status"] == 0) & used[H["num"]] & np.array([fate.get(int(x), 0) != 2 for x in task_of(H["num"])])
    q = ok[who]
    sq[t] = np.bincount(word[q], push[q].astype(float) ** 2, V)
    lin[t] = np.bincount(word[q], push[q], V)
np.savez(W + "hist.npz", sq=sq, lin=lin)
print("done", sq.sum())
