"""Test (a): the reward of every single response, read from the change between two neighbouring saves, against the logged reward.
    change of a row = sum over responses of  b_i x (dose / usual size) x (part arrived)  + common pushes + error,      b_i small and random, solved for all responses at once (conjugate gradients)
Unknown are the responses to questions with unequal rewards; the others push as one group each. Direction, row weights and the size of one success come from the claimed rewards of the other half of the questions:
the rewards of the half that is read only say which of its questions were rewarded unequally.
    python single.py <run>        writes readings.npz for the audit (audit.py) and single.json"""
import json
import sys

from base import ctypes, keep, lib, ptr, say, write
import numpy as np
from pathlib import Path
from world import World

FAR, STILL, UNEQUAL = 31000, .02, .1                                       # stretches with more responses are not read; pushes of which less than this part arrives are left out; a question counts if one of its responses is this far from the mean


def half_of(t):
    """which half of the questions: drawn once per step"""
    return (np.random.default_rng([73, t.k]).permutation(t.G) % 2)[t.g]


def unequal(t):
    m = np.zeros(t.G)
    np.maximum.at(m, t.g, np.abs(t.pay))
    return m[t.g] > UNEQUAL


class Sparse:
    """pushes of the unknown responses, rows x responses"""
    def __init__(s, row, ans, x, n, m):
        s.row, s.ans, s.x = (np.concatenate(v) if isinstance(v, list) else v for v in (row, ans, x))
        s.n, s.m = n, m

    def times(s, b):
        out = np.zeros(s.n)
        lib.times(ctypes.c_int64(len(s.x)), ptr(s.row), ptr(s.ans), ptr(s.x), 1, ptr(b), ptr(out))
        return out

    def back(s, r):
        out = np.zeros(s.m)
        lib.back(ctypes.c_int64(len(s.x)), ptr(s.row), ptr(s.ans), ptr(s.x), 1, ptr(r), ptr(out))
        return out


def gather(run, a, b, q):
    """entries of all unknown responses of the stretch and of the steps before it whose push still arrives; common pushes; who the responses are"""
    at = np.full(run.R + 1, -1, np.int64)
    at[q] = np.arange(len(q))
    row, ans, xs, common, who, n = [], [], [], np.zeros((run.R + 1, 6)), [], 0
    for t, i, x, N, la in run.pushes(first=max(1, a - run.back), last=b):
        T = run.arrived(t, a, b)
        if np.abs(T).max() < STILL:
            continue
        u = t.on & unequal(t)
        r, i_, v = np.repeat(at[i], np.diff(t.rp)), np.repeat(i, np.diff(t.rp)), x * T[t.a]
        for c, g in enumerate((u, t.on & ~u & (t.S == 0), t.on & ~u & (t.S > 0))):
            common[:, c] += np.bincount(i_[g[t.a]] % (run.R + 1), v[g[t.a]], run.R + 1)
        common[:run.R, 3:] += float(T.mean()) * np.stack([.05 / N, la / N, np.minimum(la, .05) / N], 1)
        number = np.cumsum(u) - 1 + n
        e = u[t.a] & (r >= 0)
        row.append(r[e].astype(np.int32)), ans.append(number[t.a[e]].astype(np.int32)), xs.append(v[e].astype(np.float32))
        j = np.flatnonzero(u)
        text = lambda v: np.zeros(len(j), "<U1") if v is None else np.asarray(v)[j].astype(str)
        who.append(dict(step=np.full(len(j), t.k), response=j, question=t.g[j], r=t.r[j], pay=t.pay[j], L=t.L[j], half=half_of(t)[j], label=text(t.label), problem=text(t.problem)))
        n += len(j)
    who = {k: np.concatenate([w[k] for w in who]) for k in who[0]}
    return Sparse(row, ans, xs, len(q), n), common[q], who


def solve(X, C, W, spread, rounds=300):
    """readings in successes"""
    if not X.m or not np.isfinite(spread):
        return np.zeros(X.m)
    s = np.sqrt(W.w) * W.un
    Q, _ = np.linalg.qr(np.c_[C] * np.sqrt(W.w)[:, None] / np.maximum(np.sqrt((C ** 2 * W.w[:, None]).sum(0)), 1e-30))
    off = lambda r: r - Q @ (Q.T @ r)
    A = lambda b: b + spread * X.back(s * off(s * X.times(spread * b)))
    d = 1 + spread ** 2 * Sparse(X.row, X.ans, X.x ** 2, X.n, X.m).back(s ** 2)
    r = spread * X.back(s * off(np.sqrt(W.w) * W.y))
    b, z = np.zeros(X.m), r / d
    p, rz, r0 = z.copy(), r @ z, np.sqrt(r @ r)
    for k in range(rounds):
        Ap = A(p)
        al = rz / (p @ Ap)
        b += al * p
        r -= al * Ap
        if np.sqrt(r @ r) < 1e-5 * r0:
            break
        z = r / d
        rz, old = r @ z, rz
        p = z + rz / old * p
    return b * spread


def read(run, a, b, foreign=None):
    """-> who and reading of every unknown response of the steps a + 1 .. b"""
    out = None
    for half in (0, 1):
        W = World(run, a, b, known=lambda t: half_of(t) != half, foreign=foreign)
        X, C, who = gather(run, a, b, W.q)
        other = who["half"] != half
        got = solve(X, C, W, float(np.sqrt((who["pay"][other] ** 2).mean())))
        if out is None:
            out, reading = who, np.zeros(len(got))
        reading[~other] = got[~other]
        del X
    now = out["step"] > a
    return {k: v[now] for k, v in out.items()} | dict(read=reading[now], save=np.full(int(now.sum()), b))


def pairs(d, score="read"):
    """a success and a failure of the same question: how often is the success read higher? ties count one half -> right, pairs, by question"""
    q = np.unique(d["step"].astype(np.int64) * 10000 + d["question"], return_inverse=True)[1]
    o = np.argsort(q, kind="stable")
    cut = np.flatnonzero(np.diff(q[o])) + 1
    won, many = [], []
    for i in np.split(o, cut):
        w, l = d[score][i[d["r"][i] > .5]], d[score][i[d["r"][i] < .5]]
        x = w[:, None] - l[None]
        won.append((x > 0).sum() + .5 * (x == 0).sum())
        many.append(x.size)
    return np.array(won, float), np.array(many, float)


def share(d, score="read"):
    """share of right pairs with its 95 % interval (questions drawn again), pairs, questions with both kinds"""
    w, m = pairs(d, score) if d is not None and len(d[score]) else (np.zeros(0), np.zeros(0))
    w, m = w[m > 0], m[m > 0]
    if not len(m):
        return dict(share=.5, low=0., high=1., pairs=0, questions=0)
    dice = np.random.default_rng(0)
    B = [w[i].sum() / m[i].sum() for i in (dice.integers(len(m), size=len(m)) for _ in range(400))]
    return dict(share=float(w.sum() / m.sum()), low=float(np.quantile(B, .025)), high=float(np.quantile(B, .975)), pairs=int(m.sum()), questions=len(m))


def stretches(run):
    """neighbouring saves (the start is one) that lie close enough -> [(a, b, responses)], and the stretches that are too long"""
    many = {k: t.N for k in range(1, run.last + 1) if (t := run.step(k)) is not None}
    s = [0] + [x for x in run.saves if x <= run.last]
    s = [(a, b, sum(many.get(k, 0) for k in range(a + 1, b + 1))) for a, b in zip(s, s[1:])]
    return [x for x in s if x[2] <= FAR], [x for x in s if x[2] > FAR]


KEYS = ("step", "response", "question", "r", "pay", "L", "half", "label", "problem", "read", "save")


def attempt(run, a, b, foreign=None):
    """the reading, or None where the sums break down, for example because no question of the stretch was rewarded unequally"""
    try:
        d = read(run, a, b, foreign)
        if np.isfinite(d["read"]).all():
            return d
        why = "numbers that are none"
    except (ArithmeticError, ValueError, TypeError, np.linalg.LinAlgError) as e:
        why = f"{type(e).__name__} {e}"
    say(f"steps {a + 1} to {b} cannot be read", "with foreign weights" if foreign else "", why)


def stretch(run, a, b, many, other):
    """readings of a stretch, their score, and the control: the same responses beside the change of another stretch"""
    d = attempt(run, a, b)
    if d is None:
        return {k: np.zeros(0) for k in KEYS}, dict(a=a, b=b, responses=many, unknown=0, correlation=0., **share(None), foreign=None, other=other)
    s, f = share(d), attempt(run, a, b, other[:2]) if other else None
    c = float(np.nan_to_num(np.corrcoef(d["read"], d["pay"])[0, 1])) if len(d["read"]) > 2 else 0.
    return d, dict(a=a, b=b, responses=many, unknown=len(d["read"]), correlation=c, **s, foreign=None if f is None else share(f), other=other)


def main(name):
    from pick import RUNS, pick
    run, folder = pick(name)
    Path(folder).mkdir(parents=True, exist_ok=True)
    near, far = stretches(run)
    if name.startswith("r3"):
        near = [x for x in near if x[0] > 0]                               # at the start of the 16-bit runs hardly a number has changed yet; the paper reads from the second save on
    done, rows, none = [], [], {k: np.zeros(0) for k in KEYS}
    for a, b, many in near:
        file = Path(folder) / f"stretch_{a}_{b}.npz"                       # a stopped program goes on with the next stretch
        if name in RUNS and file.exists():
            z = np.load(file)
            d, x = {k: z[k] for k in KEYS}, json.loads(str(z["score"]))
        else:
            other = max((x for x in near if x[:2] != (a, b)), key=lambda x: (min(abs(x[0] - b), abs(a - x[1])) >= 10, -abs(x[2] - many)), default=None)
            d, x = stretch(run, a, b, many, other)
            if name in RUNS:
                write(file, score=np.array(json.dumps(x)), **{k: d[k] for k in KEYS})
        done.append(d)
        rows.append(x)
        say("steps %d to %d, %d responses apart: %.3f (%.3f to %.3f) of %d pairs in %d questions, r with the logged reward %.2f"
            % (a + 1, b, many, x["share"], x["low"], x["high"], x["pairs"], x["questions"], x["correlation"]), "| with the change of steps %d to %d: %.3f" % (x["other"][0] + 1, x["other"][1], x["foreign"]["share"]) if x["foreign"] else "")
    whole = {k: np.concatenate([d[k] for d in done if len(d["read"])] or [none[k]]) for k in KEYS}
    write(Path(folder) / "readings.npz", **whole)
    control = [x["foreign"] for x in rows if x["foreign"]]
    r = dict(stretches=rows, whole=share(whole), too_far=far, foreign=float(np.average([c["share"] for c in control], weights=[max(c["pairs"], 1) for c in control])) if control else None)
    say("all: %.4f (%.4f to %.4f) of %d pairs in %d questions" % tuple(r["whole"][k] for k in ("share", "low", "high", "pairs", "questions")), "| with foreign weights", r["foreign"], "| not read, too far apart:", far)
    keep(Path(folder) / "single.json", r)


if __name__ == "__main__":
    main(sys.argv[1])
