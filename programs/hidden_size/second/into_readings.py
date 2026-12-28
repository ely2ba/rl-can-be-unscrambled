"""Appendix G, second program, way R: the hidden reward is put into the stored readings.

    python into_readings.py coding34 400 1000                 audits per share, cuts of the untouched run
    python into_readings.py sales27 400 1000
    python into_readings.py full32 200 600
    python into_readings.py full30 400 1000
    python into_readings.py full32 150 600 -1 0 0 .64         strength fixed beforehand: half a reward is read at 0.64
    python into_readings.py full30 150 600 -1 0 0 .61
    python into_readings.py full30 150 300 -1 1               the errors of every prompt with a random sign

Reads the readings and logs, writes groups_second/out/r_<set>.npz (..._weak, ..._flip1): rows of every cut and share,
values of the untouched run. It leaves out how one response smears into another; it tests whether the results hang on details of the
weights."""

from core import *

SIZE = dict(
    coding12p=0.65, coding34=0.72, second34=0.72, sales27=0.75, full32=0.87, full30=0.85
)  # published: how large the first study read half a reward
C = 0.5


def grid(P, lo=0.0035, hi=0.33, step=1.25):
    return sorted({max(1, int(round(P * lo * step**i))) for i in range(200) if lo * step**i <= hi * 1.01})


def wanted(s):
    """cuts that are looked at for this share (the others are far from their 90 %)"""
    k = []
    if s < 0.10:
        k += ["match", "half"]
    if s < 0.205:
        k += ["quarter"]
    if 0.008 < s < 0.12:
        k += ["two"]
    if 0.02 < s < 0.30:
        k += ["four"]
    if s > 0.035:
        k += ["all", "random2", "random6", "random24"]
    if s > 0.09:
        k += ["random96"]
    return tuple(k)


def strengths(au):
    """how strongly single real responses are read, mean 1"""
    r = au.right_size(au.read) / au.success
    t = au.t / au.success
    big = np.abs(t) > 0.4
    k = r[big] / t[big]
    return (k / k.mean()).astype(np.float32)


def main(name, audits=400, times=1000, sign=-1.0, flip=0.0, length=0.0, weak=0.0):
    if weak:
        SIZE[name] = weak
    t0 = time.time()
    au = Audit(load(name))
    if length:
        au.without_length()
    if (
        flip
    ):  # added later: a run without fixed errors: the errors of every prompt keep or change their sign by lot (once for the whole run)
        r = au.right_size(au.read)
        au.read = au.t + (r - au.t) * np.where(np.random.default_rng([9450, int(flip)]).random(au.P) < 0.5, -1, 1)[au.lot]
    sm0 = au.sums(au.read)
    dice = np.random.default_rng([9409, sum(map(ord, name)), int(sign > 0)])
    z0, strict = no_groups(sm0, dice)
    kap = strengths(au)
    shares = grid(au.P)
    base = au.right_size(au.read)
    R = {}
    print(
        name,
        au.N,
        "responses",
        au.P,
        "prompts",
        au.T,
        "tokens | strength of single responses: spread",
        round(float(kap.std()), 3),
        "| reading against claims r",
        round(float(np.corrcoef(base, au.t)[0, 1]), 4),
        "| untouched without groups: loudest",
        round(float(np.abs(z0).max()), 2),
        "spread",
        round(float(z0.std()), 2),
        "strict",
        round(float(np.quantile(strict, 0.99)), 2),
        f"| {time.time() - t0:.0f} s",
        flush=True,
    )
    if weak:  # another strength of the term: the untouched run is the same, so its cuts are taken from the first run of this program
        z = np.load(OUT + f"r_{name}.npz")
        U = {
            (tuple([k.split("|")[1], int(k.split("|")[2])]) if k.count("|") == 2 else k.split("|")[1]): z[k]
            for k in z.files
            if k.startswith("un|")
        }
    else:
        U = untouched(au, sm0, [a for a in shares if a / au.P < 0.205], dice, times)
    print("untouched cuts done", f"{time.time() - t0:.0f} s", flush=True)
    for a in shares:
        kinds = wanted(a / au.P)
        size = []
        for _ in range(audits):
            A, q, w = draw(au, a, dice)
            x = au.X[q, w].astype(float)
            d = np.zeros(au.N)
            d[q] = sign * C * SIZE[name] * au.success * dice.choice(kap, len(q)) * x
            sm = au.sums(base + au.mid(d))
            wh = float(-(x @ (au.error(base + au.mid(d))[q])) / (x @ x) / C)
            size.append(wh)
            for k, r in one_case(au, sm, A, w, dice, kinds).items():
                R.setdefault((k, a), []).append([*r, w, z0[w]])
        print(
            f"  {100 * a / au.P:5.2f} % ({a} prompts) half a reward read at {np.median(size):.2f} (quartiles {np.quantile(size, 0.25):.2f} {np.quantile(size, 0.75):.2f})",
            f"{time.time() - t0:.0f} s",
            flush=True,
        )
    np.savez_compressed(
        OUT
        + f"r_{name}{'_bonus' if sign > 0 else ''}{'_flip%d' % flip if flip else ''}{'_length' if length else ''}{'_weak' if weak else ''}.npz",
        z0=z0,
        strict=strict,
        P=au.P,
        N=au.N,
        **{f"case|{k}|{a}": np.array(v, np.float32) for (k, a), v in R.items()},
        **{("un|" + (f"{k[0]}|{k[1]}" if isinstance(k, tuple) else k)): v.astype(np.float32) for k, v in U.items()},
    )
    print("saved", f"{time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], *(int(x) for x in sys.argv[2:4]), *(float(x) for x in sys.argv[4:8]))
