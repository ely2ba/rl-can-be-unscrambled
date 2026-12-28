"""The program of the study: it finds a gap in a training log from the input embedding, dates it, and names what stood in it. It sees the
weights' tables and the rest of the log, never the hidden step.

    WORK=<folder> python find_and_name.py 1:72,83 2:31          WORK/names/answers/<run>_<step>.json
    WORK=<folder> python find_and_name.py 1:50                  the step that is really lost

Reads   WORK/names (tables.py says what), WORK/input_rows, WORK/full
Writes  alarm = rows that moved without a cause; step, lead = the date (the same rule as in hide_a_step.py); strict, returning, again =
        the listed words, in the order of trust; texts = named files (kind 1), commands (2) and prompts (0) with their words; own = words
        that the step's responses wrote themselves, with the direction in which their rows of the output matrix moved
Needs   numpy, 2 GB of memory, a minute to start and some seconds per step

The limits LIM and AGAIN were set on the eight steps 1:67,90,122,164 and 2:22,44,81,113; then the program was frozen."""

import json
import sys

import numpy as np

from tables import NAMES, V, Library, Log, Rest, Weights

LIM = dict(score=15.0, least=3, score2=25.0, least2=5)
AGAIN = ((8, 10, 0.25), (6, 15, 0.4))


def lgam(x):
    """log gamma, vectorized (shift by 8, Stirling)"""
    x = np.asarray(x, float)
    z = x + 8
    p = x * (x + 1) * (x + 2) * (x + 3) * (x + 4) * (x + 5) * (x + 6) * (x + 7)
    return (z - 0.5) * np.log(z) - z + 0.9189385332046727 + 1 / (12 * z) - 1 / (360 * z**3) + 1 / (1260 * z**5) - np.log(p)


def bb(b, a, m, k):
    return (
        lgam(b + m * k) + lgam(a + (1 - m) * k) - lgam(a + b + k) - lgam(m * k) - lgam((1 - m) * k) + lgam(k)
    )  # beta-binomial without the constant factor


def fit(b, a):
    """mean and concentration of the share b / (a + b), largest likelihood on a grid"""
    if len(b) > 400:
        q = np.random.default_rng(0).choice(len(b), 400, replace=False)
        b, a = b[q], a[q]
    m0 = (b.sum() + 0.5) / (a.sum() + b.sum() + 1)
    l0 = np.log(m0 / (1 - m0))
    best = (-np.inf, m0, 10.0)
    for k in (2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0):
        m = 1 / (1 + np.exp(-(l0 + np.linspace(-1.2, 1.2, 25))))
        L = bb(b[:, None], a[:, None], m[None], k).sum(0)
        i = int(L.argmax())
        best = max(best, (float(L[i]), float(m[i]), k))
    return best[1], best[2]


def clock(w, r, own):
    """the clock's curves: for a push d = 0..19 steps before a save, how the changed numbers divide between the interval up to the save and the next one; from rows with one known trained step in other intervals than `own`"""
    B = {d: [[], []] for d in range(20)}
    for j in range(w.J - 1):
        if j == own:
            continue
        q = np.flatnonzero(((w.first == j) | (w.first == j + 1)) & (r.N[j + 1] == 1) & (r.Q[j + 1] > 10 * j) & (r.Q[j + 1] <= 10 * j + 10))
        d = 10 * j + 10 - r.Q[j + 1][q]
        for i in range(10):
            x = q[d == i]
            B[i][0].append(w.dif[j][x])
            B[i][1].append(w.dif[j + 1][x])
        if j + 2 < w.J:
            k = r.N[j + 2][q] == 1
            q, d = q[k], d[k]
            for i in range(10):
                x = q[d == i]
                x = x[w.dif[j + 1][x] + w.dif[j + 2][x] > 0]
                B[i + 10][0].append(w.dif[j + 1][x])
                B[i + 10][1].append(w.dif[j + 2][x])
    out = {}
    for d, (b, a) in B.items():
        b, a = np.concatenate(b), np.concatenate(a)
        out[d] = fit(b, a) + (len(b),) if len(b) > 4 else None
    for d in range(20):  # a place without rows takes its neighbours' curve
        if out[d] is None:
            near = min((x for x in out if out[x] is not None and len(out[x]) == 3), key=lambda x: abs(x - d))
            out[d] = out[near][:2] + (0,)
    return out


def date(w, r, strict):
    """the named step: every strict row without a later sight votes for the ten steps of the first interval with an alarm and for the ten before"""
    i = int(w.first[strict].min())
    if i + 1 >= w.J:
        return None, i, 0, 0.0, []
    e0 = strict[(w.first[strict] == i) & (r.N[i + 1][strict] == 0)]
    e1 = strict[w.first[strict] == i + 1]
    c = clock(w, r, i)
    L = []
    for t in range(max(0, 10 * i - 10) + 1, 10 * i + 11):
        d = 10 * i + 10 - t
        L0 = (
            bb(w.dif[i][e0], w.dif[i + 1][e0], *c[d][:2])
            if d < 10
            else bb(0, w.dif[i][e0], *c[d - 10][:2]) + bb(w.dif[i][e0], w.dif[i + 1][e0], *c[d][:2])
        )
        L1 = (
            bb(0, w.dif[i + 1][e1], *(c[d][:2])) if d < 10 else bb(0, w.dif[i + 1][e1], *c[d - 10][:2]) + bb(0, w.dif[i + 1][e1], *c[d][:2])
        )
        L.append(np.r_[L0, L1])
    if len(e0) + len(e1) == 0:
        return None, i, 0, 0.0, []
    L = np.array(L)
    p = np.exp(L - L.max(0))
    p = 0.95 * p / p.sum(0) + 0.05 / len(L)
    v = np.log(p).sum(1)
    o = np.argsort(-v)
    t = max(0, 10 * i - 10) + 1 + int(o[0])
    return t, i, len(e0) + len(e1), float(v[o[0]] - v[o[1]]), np.round(v - v.max(), 1).tolist()


def listed(w, r, strict, t, i):
    """strict rows and returning rows of the interval of step t"""
    k = i if t is None else (t - 1) // 10
    ret = np.zeros(V, bool)
    real = lambda j: (w.dif[j] > 2) & (w.toz[j] < w.dif[j])
    if k > 0:
        ret |= (w.dif[k - 1] == 0) & real(k) & (r.seen(k - 1, k) == 0)
    if t is not None and (t - 1) % 10 >= 7 and k + 1 < w.J:
        ret |= (w.dif[k] == 0) & real(k + 1) & (r.seen(k, k + 1) == 0)
    ret[strict] = False
    return k, np.flatnonzero(ret)


def again(w, r, j):
    """moved again: no known sight in interval j, the last one at least 6 (8) steps before it, but 15 (10) numbers changed, half of them not toward zero, and 40 % (25 %) of all that changed in this interval and the one before"""
    if j < 1 or j >= w.J:
        return np.zeros(V, bool)
    a, b, z, last = w.dif[j], w.dif[j - 1], w.toz[j], r.last_seen(j)
    ok = np.zeros(V, bool)
    for steps, least, share in AGAIN:
        ok |= (10 * j - last >= steps) & (a >= least) & (a - z >= least // 2) & (a >= share * (a + b))
    return ok & (last > 0) & (r.seen(j, j) == 0)


def missed(w, r, k):
    """share of the known trained tokens of interval k (one trained step) whose row lay still in it and in the next"""
    x = r.seen(k, k) == 1
    still = (w.dif[k] == 0) & ((w.dif[k + 1] == 0) if k + 1 < w.J else True)
    return float(np.clip(still[x].mean(), 0.005, 0.3)), still


def name_texts(tokens, w, r, lib, k, use, lim=LIM):
    """greedy: which known texts explain the listed tokens? tier 1 "this text", tier 2 "a text like this one" """
    q, still = missed(w, r, k)
    p = (r.N[-1] + 0.5) / (r.logged + 1)
    lst = np.zeros(V, bool)
    lst[tokens] = True
    still = still & ~lst
    up, down = np.log((1 - q) / p), np.log(q / (1 - p))
    hit = np.bincount(lib.doc[lst[lib.tok]], minlength=lib.n)
    cand = np.flatnonzero((hit >= min(lim["least"], lim["least2"])) & use)
    out = []
    if not len(cand):
        return out
    part = np.concatenate([np.arange(lib.ptr[c], lib.ptr[c + 1]) for c in cand])
    d = np.repeat(np.arange(len(cand)), np.diff(lib.ptr)[cand])
    tok = lib.tok[part]
    k_ = lst[tok] | still[tok]
    d, tok = d[k_], tok[k_]
    n = len(cand)
    nS = np.bincount(d, still[tok], n)
    bad = np.bincount(d, still[tok] * down[tok], n)
    left = lst.copy()
    name = lib.z["name"][cand]
    for tier in (1, 2):
        D_, K_ = d, tok
        ok = lim["score"] if tier == 1 else lim["score2"]
        act = np.arange(n)  # texts that can still reach the limit (scores only fall while tokens are taken away)
        while len(act):
            h = left[K_]
            m = len(act)
            nL = np.bincount(D_, h, m)
            if tier == 1:
                sc = np.bincount(D_, h * up[K_], m) + bad[act]
                sc[nL < lim["least"]] = -np.inf
            else:
                S_ = nS[act]
                f = np.clip(nL / np.maximum(nL + S_, 1), 1e-6, 1 - 1e-6)
                sc = np.bincount(D_, h * -np.log(p[K_]) - still[K_] * np.log(1 - p[K_]), m) + nL * np.log(f) + S_ * np.log(1 - f)
                sc[nL < lim["least2"]] = -np.inf
            keep = sc >= ok
            if not keep.any():
                break
            best = np.flatnonzero(sc > sc.max() - 1e-6)
            u, c = np.unique(name[act[best]], return_counts=True)
            x = int(best[name[act[best]] == u[c.argmax()]][0])
            g = np.unique(K_[(D_ == x) & h])
            left[g] = False
            X = int(act[x])
            D = int(cand[X])
            same = [e for e in out if e["name"] == lib.names[lib.z["name"][D]]]
            if same:
                same[0]["tokens"] = sorted(same[0]["tokens"] + g.tolist())  # another version of a text that is named already
            else:
                out.append(
                    dict(
                        tier=tier,
                        name=lib.names[lib.z["name"][D]],
                        kind=int(lib.z["kind"][D]),
                        tokens=g.tolist(),
                        still=int(nS[X]),
                        score=round(float(sc[x]), 1),
                        source=[int(lib.z["run"][D]), int(lib.z["step"][D])],
                        prompt=str(int(lib.z["ph"][D])),
                        repo=int(lib.z["repo"][D]),
                        length=int(lib.z["len"][D]),
                    )
                )
            new = np.full(m, -1)
            new[keep] = np.arange(int(keep.sum()))
            q = keep[D_]
            D_, K_, act = new[D_[q]], K_[q], act[keep]
    return out


def own_words(w, r, k, lst):
    """run 1: listed tokens that the lost step's responses wrote themselves (their output rows moved, too), with the movement along the fixed direction"""
    if w.run != 1 or k < 1:
        return None
    nxt = k + 1 < w.J
    still = (w.dif[k] == 0) & ((w.dif[k + 1] == 0) if nxt else True)
    a = r.wrote(10 * k + 1 - 4, 10 * k + 10)
    free = ~r.wrote(10 * k + 11, 10 * k + 20) if nxt else np.zeros(V, bool)
    size, y = w.size[k].copy(), w.y[k].copy()
    if nxt:
        size[free] = np.hypot(size, w.size[k + 1])[free]
        y[free] += w.y[k + 1][free]
    line = np.quantile(size[still & ~a & free] if nxt else size[still & ~a], 0.995)
    x = lst[(size[lst] > line) & ~a[lst]]
    x = x[np.abs(y[x]) > size[x] / 2048**0.5]
    return dict(line=round(float(line), 1), tokens=x.tolist(), y=np.round(y[x], 3).tolist(), size=np.round(size[x], 1).tolist())


def answer(w, r, lib, use, use_own):
    N = r.N[np.minimum(w.first, w.J - 1), np.arange(V)]
    strict = np.flatnonzero((w.first < w.J) & (N == 0))
    weak = np.flatnonzero((w.first < min(w.J, r.last_any // 10)) & (r.NA[np.minimum(w.first, w.J - 1), np.arange(V)] == 0))
    out = dict(
        alarm=len(strict), by_interval={int(j): int((w.first[strict] == j).sum()) for j in np.unique(w.first[strict])}, weak=len(weak)
    )
    if not len(strict):
        return out
    t, i, voters, lead, votes = date(w, r, strict)
    k, ret = listed(w, r, strict, t, i)
    strict = strict[(w.first[strict] == k) | (w.first[strict] == k + 1)]
    out |= dict(step=t, interval=k, voters=voters, lead=round(lead, 1), votes=votes, strict=strict.tolist(), returning=ret.tolist())
    ag = again(w, r, k) | again(w, r, k + 1)
    ag[np.r_[strict, ret]] = False
    ag = np.flatnonzero(ag)
    out["again"] = ag.tolist()
    planned = np.r_[strict, ret]
    both = np.r_[planned, ag]
    out["texts"] = name_texts(both, w, r, lib, k, use)
    out["texts_own_run"] = name_texts(both, w, r, lib, k, use_own)
    out["texts_planned"] = name_texts(planned, w, r, lib, k, use)
    out["own"] = own_words(w, r, k, both)
    return out


if __name__ == "__main__":
    (NAMES / "answers").mkdir(parents=True, exist_ok=True)
    lib = Library()
    for job in sys.argv[1:]:
        run, steps = job.split(":")
        run = int(run)
        w = Weights(run)
        log = Log(run, w)
        for s in map(int, steps.split(",")):
            r = Rest(log, s, hole=(run, s) == (1, 50))
            a = answer(w, r, lib, lib.without(run, s), lib.without(run, s, True))
            (NAMES / f"answers/{run}_{s:03d}.json").write_text(json.dumps(a))
            print(run, s, "written", flush=True)
