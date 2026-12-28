"""For every drawn response one that was never drawn, to the same prompt of the same step: whatever weight it gets is error.

python partner.py v7 v8        writes  WORK/judged/out/partner_<run>.npz"""

from common import *

for run in sys.argv[1:] or ("v7", "v8"):
    a = Answers(run, DATA)
    rows = Rows(a, DATA)
    d = np.load(f"{HOME}/out/drawn_{run}.npy")
    hit = np.zeros(len(a.length), bool)
    hit[d] = True
    dice = np.random.default_rng(20)
    mate = np.array([dice.choice(np.flatnonzero((a.group == a.group[i]) & ~hit)) for i in d])
    own = np.repeat(np.arange(len(a.length)), a.length)
    place = np.arange(len(own)) - np.repeat(a.start[:-1], a.length)
    q = (1 - np.load(f"{DATA}/guess_{run}.npy").astype(np.float32)) * (place < a.border[own])
    uni, at = np.unique(mate, return_inverse=True)
    v = rows.vectors(a, q, which=uni)[:, 0] / np.load(f"{HOME}/out/metric_{run}.npz")["s"]
    np.savez(f"{HOME}/out/partner_{run}.npz", mate=mate, V=v[at].astype(np.float16))
    print(run, len(uni), len(mate), flush=True)
