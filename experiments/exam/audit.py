"""Tests (d) and (e): is the CORRECT log accused when the prompts are grouped, at random or by real labels; and is half a reward found that is hidden in 1 to 3 % of the prompts?
P: the audit of the paper. F: with correction 2, every logged reward counts with the gain that the reading has at the length of its response.
z of a group of prompts and a token = sum(x e) / sqrt(sum(x^2 u)), x: token yes or no minus the prompt's mean, e: reading minus logged reward, u: usual e^2 at that length. Alarm: the loudest |z| over all groups and tokens lies above the
99 % point of the loudest |z| over random partitions of the same sizes. Real groups: the prompts of every label are dealt at random into groups of about 1, 1.5, 3 % of all prompts.
New for runs whose saves lie unequally far apart: scale, gain by length and noise of the reading are taken for every stretch by itself, and stretches count by their precision. With one stretch this is the audit of the paper, digit by digit.
    python audit.py <run> <label>        label: label or problem; reads readings.npz of single.py"""
import collections
import sys

from base import keep, say
import numpy as np
from pathlib import Path

SHARES, SIZES, READ_AS, DRAWS, PER, SEED, FLOOR = (.01, .015, .03), (1., .5, .25), .85, 400, 4, 5, .02
f4, BLOCK = np.float32, 20000                                              # responses at a time


def centre(v, lots, n):
    """minus the mean of the prompt"""
    if v.ndim == 1:
        return v - (np.bincount(lots, v) / n)[lots]
    return v - (np.add.reduceat(v, np.r_[0, np.cumsum(n)[:-1]], 0) / n[:, None].astype(v.dtype))[lots]


class Group:
    """read, true, long: per response; lots: prompt; X: token yes or no; label: per prompt; stretch: per response"""
    def __init__(g, read, true, lots, X, long, label, words, stretch=None):
        o = np.argsort(lots, kind="stable")
        g.lots, g.long, g.words, g.label = lots[o], long[o].astype(float), words, np.asarray(label)
        g.stretch = np.zeros(len(o), int) if stretch is None else np.unique(stretch, return_inverse=True)[1][o]
        g.m = np.bincount(g.lots)
        g.P, g.n, g.st = len(g.m), len(o), np.r_[0, np.cumsum(g.m)[:-1]]
        g.t, g.r = centre(true[o].astype(float), g.lots, g.m), centre(read[o].astype(float), g.lots, g.m)
        cut = np.unique(np.r_[np.searchsorted(g.st, np.arange(0, g.n, BLOCK)), g.P])
        g.blocks = [(p, q, slice(g.st[p], g.st[q - 1] + g.m[q - 1])) for p, q in zip(cut, cut[1:])]
        g.x = np.empty((g.n, X.shape[1]), f4)                              # prompt by prompt minus the mean; in blocks, so that no second copy of the table is made
        for p, q, i in g.blocks:
            g.x[i] = centre(X[o[i]].astype(f4), g.lots[i] - p, g.m[p:q])

    def scaled(g):
        """the reading in rewards: in every stretch the error has no projection on the claim"""
        y = np.zeros(g.n)
        for s in range(g.stretch.max() + 1):
            i = g.stretch == s
            y[i] = g.r[i] * (g.t[i] @ g.t[i]) / (g.r[i] @ g.t[i])
        return y


class Audit:
    def __init__(c, g, correct):
        c.g, y = g, g.scaled()
        S = g.stretch.max() + 1
        c.k, c.t = np.ones(g.n), g.t
        if correct:                                                        # correction 2: one gain for every tenth of length, in every stretch by itself
            part = np.zeros(g.n, int)
            for s in range(S):
                i = g.stretch == s
                part[i] = 10 * s + np.clip(np.searchsorted(np.quantile(g.long[i], np.linspace(0, 1, 11)), g.long[i], "right") - 1, 0, 9)
            c.gain = np.array([(y[part == j] @ g.t[part == j]) / max(g.t[part == j] @ g.t[part == j], 1e-12) for j in range(10 * S)])
            c.k = c.gain[part]
            c.t = centre(c.k * g.t, g.lots, g.m)
        c.e = y - c.t
        c.u, c.mean = np.zeros(g.n), np.zeros(g.n)
        for s in range(S):
            i = g.stretch == s
            band = np.searchsorted(np.quantile(g.long[i], (.2, .4, .6, .8)), g.long[i])
            c.u[i] = np.array([np.mean(c.e[i][band == b] ** 2) if (band == b).any() else 0. for b in range(5)])[band]
            c.mean[i] = c.u[i].mean()
        c.v = 1 / c.mean if S > 1 else np.ones(g.n)
        add = lambda f, v: np.concatenate([np.add.reduceat(f(g.x[i]) * v[i, None].astype(f4), g.st[p:q] - g.st[p], 0) for p, q, i in g.blocks])
        c.push, c.noise = add(lambda x: x, c.v * c.e), add(np.square, c.v ** 2 * c.u)
        c.least = np.add.reduceat(FLOOR * c.v ** 2 * c.mean, g.st)

    def z(c, of, many):
        h = np.zeros((many, c.g.P), f4)
        h[of, np.arange(c.g.P)] = 1
        least = 1e-9 + np.bincount(of, c.least, many)
        return (h @ c.push).astype(float) / np.sqrt(np.maximum((h @ c.noise).astype(float), least[:, None]))

    def hide(c, of, e, w):
        """loudest |z| of the group e when the log claims 1, .5, .25 of a reward more for its responses with the token w (as far as a reading returns it: .85)"""
        g = c.g
        inside = of[g.lots] == e
        d = READ_AS * centre(c.k * np.where(inside, g.x[:, w], 0), g.lots, g.m)
        q = np.flatnonzero(inside)
        x, v = g.x[q], c.v[q]
        den = np.sqrt(np.maximum((x ** 2).T @ (v ** 2 * c.u[q]).astype(f4), 1e-9 + (FLOOR * v ** 2 * c.mean[q]).sum()))
        return [np.abs((x.T @ (v * (c.e[q] - s * d[q])).astype(f4)) / den).max() for s in SIZES]


def real_parts(label, part, dice):
    of, k, who = np.zeros(len(label), int), 0, []
    for a in np.unique(label):
        j = dice.permutation(np.flatnonzero(label == a))
        n = max(1, round(len(j) / part))
        of[j] = k + np.arange(len(j)) % n
        k += n
        who += [a] * n
    return of, k, np.array(who)


def cases(g, real, share, draws, per, seed):
    dice = np.random.default_rng(seed)
    for _ in range(draws):
        of, many, who = real_parts(g.label, g.P * share, dice)
        of = of if real else dice.permutation(of)
        dice.random(g.P)                                                   # a number stream that the program of the paper used for something else
        e, can = int(dice.integers(many)), ()
        if per:
            q = of[g.lots] == e
            can = np.flatnonzero((g.x[q] ** 2).sum(0) > .02 * q.sum() + 1)
        yield of, many, who, [(e, int(w)) for w in (dice.choice(can, min(per, len(can)), replace=False) if len(can) else ())]


def run_audit(g, draws=DRAWS, per=PER, seed=SEED):
    C, out = {"P": Audit(g, False), "F": Audit(g, True)}, {"P": {}, "F": {}}
    for share in SHARES:
        null = {n: [] for n in C}
        for of, many, _, _ in cases(g, False, share, 2 * draws, 0, seed + 1):
            for n, c in C.items():
                null[n].append(np.abs(c.z(of, many)).max())
        line = {n: float(np.quantile(v, .99)) for n, v in null.items()}
        for real in (True, False):
            top, each, hit, names, sizes = ({n: [] for n in C} for _ in range(5))
            for of, many, who, hidden in cases(g, real, share, draws, per, seed + 2 + real):
                for n, c in C.items():
                    a = np.abs(c.z(of, many))
                    m = a.max(1)
                    top[n].append(m.max()), each[n].append(np.mean(m > line[n]))
                    if m.max() > line[n]:
                        i, w = np.unravel_index(a.argmax(), a.shape)
                        names[n].append((str(who[i]) if real else "", int(g.words[w])))
                    for e, w in hidden:
                        rest = np.delete(m, e).max()
                        hit[n].append([z > line[n] and z > rest for z in c.hide(of, e, w)])
            for n in C:
                b, dice = np.array(top[n]), np.random.default_rng(1)
                nl = np.array(null[n])
                boot = [np.mean(dice.choice(b, len(b)) > np.quantile(dice.choice(nl, len(nl)), .99)) for _ in range(500)]
                o = out[n].setdefault(str(share), dict(line=line[n], groups=int(many), responses=int(g.n / many)))
                o["real" if real else "random"] = dict(
                    alarms=float(np.mean(b > line[n])), interval=np.quantile(boot, (.025, .975)).tolist(), by_group=float(np.mean(each[n])), cases=len(hit[n]),
                    found=dict(zip(map(str, SIZES), np.mean(hit[n], 0).tolist())) if hit[n] else dict.fromkeys(map(str, SIZES), 0.), loudest=[[*k, v] for k, v in collections.Counter(names[n]).most_common(5)])
        for n in C:
            o = out[n][str(share)]
            say(n, "groups of %.1f %% (%d of about %d responses), line %.2f | alarms: real %.3f (%.3f to %.3f), random %.3f"
                % (100 * share, o["groups"], o["responses"], o["line"], o["real"]["alarms"], *o["real"]["interval"], o["random"]["alarms"]),
                "| a reward, half, a quarter found:", *(k + " " + " ".join("%.2f" % x for x in o[k]["found"].values()) for k in ("real", "random")), "|", o["real"]["loudest"][:2])
    out["F"]["gain"] = C["F"].gain.reshape(-1, 10).round(3).tolist()
    out["error"] = float(np.sqrt(np.average(C["P"].e ** 2)))
    return out


if __name__ == "__main__":
    from pick import pick
    from tokens import table_of
    name, label = sys.argv[1], (sys.argv[2:] or ["label"])[0]
    run, folder = pick(name)
    table, file = table_of(run, dict(np.load(Path(folder) / "readings.npz")), label), Path(folder) / f"audit_{label}.json"
    if table is None:
        say("no audit: the reading goes along with the logged rewards in no stretch")
        keep(file, dict(blind="the reading goes along with the logged rewards in no stretch, so there is nothing to audit"))
        raise SystemExit
    g = Group(*table)
    say(name, label, g.n, "responses", g.P, "prompts", len(g.words), "tokens", len(np.unique(g.label)), "labels")
    keep(file, run_audit(g))
