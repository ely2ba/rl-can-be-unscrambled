"""One table for the whole log: what the checkpoints say about every response; and its checksum, taken before a reward was opened.

Reads  WORK/repair32/sched.npz, fate.npz, pay_*.npz (final2.py)
Writes WORK/repair32/reading.npz and sealed_reading.txt. One entry is one response of the log (101,076):
    number, step, update                 running number, step, update (8 x step + place)
    state                                0 open, 1 trained on, 2 completed, prompt not trained on (all eight alike), 3 cut off, not trained on,
                                         4 completed, prompt thrown away, 9 outside steps 1 to 179
    p_right, half1, half2                chance of a success, from all words and from each half of them
    p_right_if_cutoff_have_own_result    the same if cut-off responses may have succeeded
    pay, raw                             expected value of reward minus mean (times 2.1); free reading"""

import datetime
import glob
import hashlib

import numpy as np
from common import W, task_of

S, fz, N = np.load(W + "sched.npz"), np.load(W + "fate.npz"), 204 * 512
F = dict(zip(fz["task"].tolist(), fz["fate"].tolist()))
num = np.flatnonzero(S["there"])
st, us, cut = S["step"][num], S["used"][num], S["cutoff"][num]
fate = np.array([F.get(int(t), -1) for t in task_of(num)])
state = np.where(cut, 3, np.where(~us, 4, np.where(fate == 1, 1, np.where(fate == 2, 2, 0)))).astype(np.int8)
state[(st < 1) | (st > 179)] = 9
col = {k: np.full(N, np.nan, np.float32) for k in ("ps", "own_ps", "pay", "raw", "h1_ps", "h2_ps")}
for f in glob.glob(W + "pay_*.npz"):
    z = np.load(f)
    for k in col:
        col[k][z["num"]] = z[k]
states = ["0 open", "1 trained", "2 completed, task not trained (all alike)", "3 cut off, not trained", "4 completed, task thrown away"]
np.savez_compressed(
    W + "reading.npz",
    number=num.astype(np.int32),
    step=st.astype(np.int16),
    update=S["upd"][num].astype(np.int16),
    state=state,
    p_right=col["ps"][num],
    p_right_if_cutoff_have_own_result=col["own_ps"][num],
    pay=col["pay"][num],
    raw=col["raw"][num],
    half1=col["h1_ps"][num],
    half2=col["h2_ps"][num],
    states=np.array([*states, "9 outside steps 1 to 179"]),
)
h = hashlib.sha256(open(W + "reading.npz", "rb").read()).hexdigest()
line = f"{datetime.datetime.now(datetime.timezone.utc):%Y-%m-%d %H:%M:%S} UTC  sha256 {h}  reading.npz\n"
open(W + "sealed_reading.txt", "w").write(line)
read = np.isfinite(col["ps"][num])
print(line, np.bincount(state), int(read.sum()), "with a reading, of these trained for certain", int((read & (state == 1)).sum()))
