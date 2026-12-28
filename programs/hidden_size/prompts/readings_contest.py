"""Appendix J, Contest-27B, 13 runs: reading, logged score, words and task of every response; and what the same reader returns if the
correct log is all there is: its own equations, m = S a with S = (A + 1)^-1 A.

    python readings_contest.py all

Unit: one point of the score. Every stretch between two checkpoints gets the spread of its logged scores.
Writes real_groups/g6/<run>.npz."""

from common import *
import contest_reader as core
from contest_reader import *

os.makedirs(E + "g6", exist_ok=True)
WH = None
for run in sys.argv[1:] if sys.argv[1] != "all" else core.N13:
    f = E + f"g6/{run}.npz"
    if os.path.exists(f):
        continue
    t0 = time.time()
    WH = filt() if WH is None else WH
    R = Run(run)
    V = through(R.V, WH)
    ch = Changes(run, WH, R.T)
    n = len(V)
    a = torch.from_numpy(R.adv.astype(np.float32))[:, None]
    parts = []
    for q in range(len(ch.w)):
        i = ch.span[q]
        k = ch.k(q)[:, None]
        A = V[i[0] : i[-1] + 1]
        e = float(((A**2).sum(1) * k[:, 0] ** 2).sum())
        parts.append((i[0], i[-1] + 1, k, (RHO / e) / ((1 - RHO) / 5120)))

    def A_(x):
        o = torch.zeros_like(x)
        for p, z, k, q in parts:
            o[p:z] += q * k * (V[p:z] @ (V[p:z].T @ (k * x[p:z])))
        return o

    b = A_(a)
    x = torch.zeros_like(b)
    r = b.clone()
    p = r.clone()
    rs = (r * r).sum()
    r0 = rs.clone()
    for it in range(40):
        Ap = p + A_(p)
        al = rs / (p * Ap).sum()
        x += al * p
        r -= al * Ap
        rn = (r * r).sum()
        if float(rn / r0) < 1e-8:
            break
        p = r + rn / rs * p
        rs = rn
    m = x[:, 0].numpy().astype(float)
    own = np.load(READINGS + f"contest/E_{run}.npz")["own"].astype(float)
    assert len(own) == n
    live = R.live
    group = R.group
    Z = R.Z
    sd = R.sd
    rd, mm, t = own * sd, m * sd, centre(R.score)
    win = np.zeros(n, int)
    for q in range(len(ch.w)):
        win[ch.own[q]] = q
    for q in range(len(ch.w)):
        i = np.flatnonzero((win == q) & live)
        for v in (rd, mm):
            c = centre(v)[i]
            v[i] = v[i] / max(c.std(), 1e-12) * t[i].std()
    bow = np.concatenate([z["bow"] for z in Z]) > 0
    j = np.flatnonzero(live)
    np.savez_compressed(
        f,
        read=rd[j],
        true=R.score[j],
        m=mm[j],
        group=group[j],
        step=R.step[j],
        long=R.n[j],
        task=R.task[j],
        conf=R.conf[j],
        bow=np.packbits(bow[j], axis=1),
        win=win[j],
    )
    c = lambda v: centre(v)[j]
    print(
        run,
        n,
        "responses, in prompts with unequal scores",
        len(j),
        "| iterations",
        it,
        "| correlation of the reading with the claim %.3f, with the claim passed through the reader %.3f"
        % (np.corrcoef(c(rd), c(R.score))[0, 1], np.corrcoef(c(rd), c(mm))[0, 1]),
        f"| {time.time() - t0:.0f} s {rss():.2f} GB",
        flush=True,
    )
    del R, V, ch, bow
