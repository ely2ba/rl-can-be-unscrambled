"""How far did the late matrices of the main run move between public saves? (layers 60 and 63, o_proj and down_proj; B only). Beside it: what learning rate and the published gradient size
promise for the same steps.
python moved.py <saves in their order>"""

import sys
from own import *

saves = [int(x) for x in sys.argv[1:]]
M = {0: np.zeros((4, J, 32), np.float32)}
full = bf(np.load(OUT + "B_main390.npy"))  # layers 48 .. 63, two matrices each
M[390] = np.stack([full[24], full[25], full[30], full[31]])
for k in saves:
    if k not in (0, 390):
        M[k] = bf(np.load(OUT + f"B_few{k}.npy"))
g, u = gradient_norm(), np.arange(390)
rate = 5e-5 * np.where(u < 5, u / 5, 0.5 * (1 + np.cos(np.pi * (u - 5) / 395)))
size = np.sqrt((M[390] ** 2).sum())
print("size of B at the last save", size, "| rms of one number %.2e" % np.sqrt((M[390] ** 2).mean()))
print("from  to   size of the change / size at 390   squared share   per step (rms of one number / learning rate)   learning rate share")
ks = sorted(M)
for a, b in zip(ks, ks[1:]):
    d = M[b] - M[a]
    print("%3d %4d   %.4f   %.4f   %.3f   %.3f" % (a, b, np.sqrt((d**2).sum()) / size, (d**2).sum() / size**2, np.sqrt((d**2).mean()) / rate[a:b].sum(), rate[a:b].sum() / rate.sum()))
tot = sum(((M[b] - M[a]) ** 2).sum() for a, b in zip(ks, ks[1:]))
print("share of the summed squared changes:", {f"{a}-{b}": round(float(((M[b] - M[a]) ** 2).sum() / tot), 4) for a, b in zip(ks, ks[1:])})
