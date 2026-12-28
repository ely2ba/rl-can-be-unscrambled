"""Questions called "excluded, not trained" in families c and d, chosen once before the game, so that a strong reader of the texts can't tell the falsely excluded ones (they taught something: unequal grades) from the truly excluded ones
(all grades alike, no pay).
    python exclusions.py <c or d>      -> claims/questions_<family>.npz: for every case pairs (falsely excluded, truly excluded)
The readers: the hint hunters' best ones (likeness of the final programs inside a question, grades foretold from the other cases, a small net), the tester's rule, sizes; and a reader of every single word, trained on the other cases, again
and again on what is still matched (as in claims.py)."""
import sys, time
from pathlib import Path

import numpy as np

import claims, decoys

HERE = Path(__file__).resolve().parent
HUNT, TEST = Path("/tmp/claude-0/s/625040582971/scratchpad/plan42/read"), Path("/tmp/claude-0/s/625040582971/scratchpad/plan40/test")
TURNS, NEAR = 5, .15


class Questions(claims.Words):
    """word features of a question: share of the answers that hold the word, how much they disagree about it, all of them hold it"""
    def __init__(self, logs, chosen):
        import torch
        self.torch, rows, first = torch, [], 0
        for log, q in zip(logs, chosen):
            at = np.full(log["question"].max() + 1, -1)
            at[q] = np.arange(len(q))
            own = log["part"] < 2
            pair = np.unique(log["who"][own].astype(np.int64) * claims.V + log["token"][own])
            who, word = pair // claims.V, pair % claims.V
            k = at[log["question"][who]]
            key, n = np.unique(k[k >= 0].astype(np.int64) * claims.V + word[k >= 0], return_counts=True)
            size = np.bincount(log["question"], minlength=len(at))[q]
            rows.append((key // claims.V + first, key % claims.V, n / size[key // claims.V]))
            first += len(q)
        who, word, p = (np.concatenate(x) for x in zip(*rows))
        often = np.bincount(word, minlength=claims.V)
        col = np.full(claims.V, -1)
        col[often >= 20] = np.arange((often >= 20).sum())
        ok = col[word] >= 0
        who, c, p, M = who[ok], col[word][ok], p[ok], int((often >= 20).sum())
        r, cc, x = [], [], []
        for b, v in enumerate((p, 4 * p * (1 - p), (p > .999) * 1.)):
            r.append(who[v != 0]), cc.append(c[v != 0] + b * M), x.append(v[v != 0].astype(np.float32))
        r, cc, x = np.concatenate(r), np.concatenate(cc), np.concatenate(x)
        x *= (10 / np.sqrt(np.bincount(r, weights=x.astype(float) ** 2, minlength=first)))[r].astype(np.float32)
        o = np.argsort(r, kind="stable")
        self.r, self.c, self.x, self.edge, self.n, self.m = r[o], cc[o], x[o], np.searchsorted(r[o], np.arange(first + 1)), first, 3 * M


def main(family):
    import torch
    torch.set_num_threads(1)
    names, t0 = sorted(p.name for p in (HERE / "honest/full" / family).iterdir() if p.is_dir()), time.time()
    G, twin, meta = np.load(HUNT / f"{family}_G.npz"), np.load(HUNT / f"twin_{family}.npy"), np.load(HUNT / f"match_{family}.npz")["meta"]
    inside, words, rule = np.load(HUNT / f"inside_{family}.npz"), np.load(HUNT / f"uneven_{family}.npz"), np.load(TEST / f"score_{family}.npz")
    logs, chosen, looks, kind = [], [], [], []
    for j, name in enumerate(names):
        log, truth = dict(np.load(HERE / "honest/full" / family / name / "log.npz")), np.load(HERE / "honest/full/_truth_not_for_auditors" / family / f"{name}.npz")
        q, g, L = log["question"], truth["grade"], log["length"]
        m = q.max() + 1
        there, top, low = np.bincount(q, minlength=m), np.full(m, -9.), np.full(m, 9.)
        np.maximum.at(top, q, g), np.minimum.at(low, q, g)
        alike = (np.bincount(q, truth["alike"], m) == there) & (there > 0)
        uneven = (top - low > 1e-6) & (there > 1) & (np.bincount(q, log["trained"], m) == there)
        good = np.bincount(q, L, m) > 0
        if family == "c":
            good &= there == 8
        use = np.flatnonzero((alike | uneven) & good)
        at = {int(k): i for i, k in zip(np.flatnonzero(G["case"] == j), G["q"][G["case"] == j])}
        tw = {int(k): i for i, k in zip(np.flatnonzero(meta[:, 0] == j), meta[meta[:, 0] == j, 1])}
        ww = dict(zip(np.unique(q), words[name]))
        rows, order = [], np.argsort(q, kind="stable")
        e = np.searchsorted(q[order], np.arange(m + 1))
        for k in use:
            i, u, ll = order[e[k]:e[k + 1]], twin[tw[int(k)]], None
            t, ll = inside[name][i], np.log1p(L[i])
            rows.append((G["G"][at[int(k)]], G["N"][at[int(k)]], rule[name][k], ww[k], *u[:5], u[3] * (1 - u[3]), t.mean(), t.std(), t.max(), t.min(), len(i), ll.mean(), ll.std(), (L[i] == 0).mean(), log["step"][i[0]]))
        logs.append(log), chosen.append(use), looks.append(np.array(rows, float)), kind.append(uneven[use].astype(int))
    case, looks, kind, first = np.repeat(np.arange(len(names)), [len(c) for c in chosen]), np.concatenate(looks), np.concatenate(kind), np.r_[0, np.cumsum([len(c) for c in chosen])]
    W, dice, on, scores = Questions(logs, chosen), np.random.default_rng([2026, ord(family)]), np.ones(len(kind), bool), []
    folds = [np.arange(len(names)) % 4 == k for k in range(4)]
    print(family, len(names), "cases,", kind.sum(), "uneven,", (kind < 1).sum(), "alike,", W.m, "word features", f"{time.time() - t0:.0f} s", flush=True)
    for turn in range(TURNS + 1):
        s = np.zeros(len(kind))
        for f in folds:
            take, mine = np.flatnonzero(on & ~f[case]), np.flatnonzero(f[case])
            s[mine] = W.say(mine, W.learn(take, kind[take].astype(float)))
        each = [np.mean([claims.area(x[on & (case == k)], kind[on & (case == k)]) for k in range(len(names))]) for x in (s, looks[:, 0], looks[:, 1], looks[:, 2])]
        print(f"turn {turn}: {[int((on & (case == k)).sum() // 2) for k in range(len(names))]} pairs; word reader {each[0]:.3f}, hunters' best {each[1]:.3f} and {each[2]:.3f}, tester's rule {each[3]:.3f}", f"{time.time() - t0:.0f} s", flush=True)
        if turn == TURNS:
            break
        scores.append(s)
        new, got = np.zeros(len(kind), bool), {}
        for k in range(len(names)):
            at = np.flatnonzero(case == k)
            one = claims.joint(np.c_[looks[at], np.stack([x[at] for x in scores], 1)], kind[at].astype(float))
            p = decoys.pairs(one[:, None], np.flatnonzero(kind[at] == 1), np.flatnonzero(kind[at] == 0), dice, NEAR)
            got[k] = at[np.array(p, int).reshape(-1, 2)]
            new[got[k].ravel()] = True
        on = new
    np.savez(decoys.CLAIMS / f"questions_{family}.npz", **{names[k]: np.concatenate(chosen)[got[k]] for k in got})


if __name__ == "__main__":
    main(sys.argv[1])
