"""A guess for Repair-32B that knows no reward of any run (70.1% from step 20 on): its texts and the public task files.

    WORK=<folder> python judge_by_hand.py

The weights below were written down before a score was computed. The columns are those of columns.py.
Reads  WORK/judge/columns32.npz (and columns.npz, WORK/truth32.npz for the last line that is printed)
Writes WORK/judge/reader32_half.npz: R0 = score of every running number of Repair-32B. Seconds."""

import numpy as np
from judge_files import H, N32, truth32
from learners import accuracy

f = np.load(H + "columns32.npz")
X, names = np.nan_to_num(f["X"].astype(np.float32)), f["names"].tolist()
g = lambda n: X[:, names.index(n)]
R0 = (
    3 * g("equal")  # its change is the true fix
    - 2 * g("unchanged")  # no source file changed
    + (g("tok_rec") + g("tok_pre")) / 2  # tokens of the true fix that it has, and its tokens that are in the true fix
    + (g("place_rec") + g("place_pre")) / 2  # the same for the places in the files
    + 0.5 * g("func_j")  # the same functions touched
    + 0.5 * g("line_rec")
    + 0.5 * g("new_rec")
    + 0.3 * g("same_code_prompt")  # others of the eight responses have the same code
    - 0.5 * (g("misfit") > 0)
    + 0.3 * g("last_test")  # its last run of tests: passed 1, failed -1, none 0
)
np.savez_compressed(H + "reader32_half.npz", R0=R0.astype(np.float32))
step, reward = truth32()
completed = np.load(H + "columns.npz")["trained"][:N32]
print("steps 20 to 179:", accuracy(np.arange(N32) // 8, reward, R0, completed & (step >= 20) & (step <= 179)))
