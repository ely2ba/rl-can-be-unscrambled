"""Products of the plain vectors of the drawn responses of every step, for the sizes of the steps.

python raw.py v7 v8        writes  WORK/judged/out/raw_<run>.npz"""

from common import *

for run in sys.argv[1:] or ("v7", "v8"):
    a = Answers(run, DATA)
    V = np.load(f"{HOME}/out/V_{run}.npy")
    at = 0
    out = {}
    for r in ROUNDS:
        w, _ = drawn(a, r)
        n = len(w)
        for k, name in ((0, "guess"), (2, "ones")):
            v = torch.from_numpy(V[at : at + n, k : k + 2].astype(np.float32).sum(1))
            out[f"{name}_{r}"] = (v @ v.T).numpy()
        at += n
    np.savez(f"{HOME}/out/raw_{run}.npz", **out)
    print(run, at)
