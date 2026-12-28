"""Hidden fines that were really trained (s1, s2) beside the same fines only calculated. The auditor has the start, the last state of the output matrix's B and the log, in which no fine stands.
All these trainings learned from the same answers; one of the four models of the one log had no fine at all. To its last state the hidden fines of s1 and s2 are added by calculation, as in the paper (only without the paper's added roughness):
the log is replayed through the trainer's Adam with and without the fine, at the strength with which the log's successes arrived in that model. Same word, same things, half a success.
  trained, calculated   pay read for the word in its subject, minus what the model without fines reads there, in parts of the half success. Main number: trained over calculated, every fine weighted with its precision
  found    an audit cuts the things into groups of eight, one of which is exactly the affected subject, and asks about every group and every word in 8 to 80 % of the answers: were the group's answers with the word paid less than their success says?
           It rings if the loudest question passes the line that 1 % of the audits of the model without fines pass, and has found the fine if this question names the right group, whatever the word. Things with another hidden fine stay out.
           Share of 100 cuts, trained and calculated. This auditor knows more than a real one: that a group fits exactly, which things to leave out, and a clean twin for the line
    python audit_twin.py <folder>          opens the truth"""
import json
import sys
from pathlib import Path

from read_twin import HERE, World, load, np, say, two
from base import center, hold, wls

THINGS, SIZE, FINE = 400, 8, json.loads((HERE / "settings.json").read_text())["secret_fine"]


class Questions:
    """for every thing and word: how far the change that the log leaves unexplained goes along with the pushes of the answers with the word (top), and the products of these pushes (low) -> any group of things by adding up.
    plants: (token, things): their calculated push beside the pushes of all words (cross)"""
    def __init__(s, run, tokens, plants, low=.08, high=.8):
        s.run, s.words = run, np.union1d(np.flatnonzero((run.share >= low) & (run.share <= high)), tokens).astype(int)
        s.asked = (run.share[s.words] >= low) & (run.share[s.words] <= high)
        s.W = W = World(run, 0, run.last)
        s.un, s.sw, n = W.un, np.sqrt(W.w), len(s.words)
        B = W.X0 / np.sqrt((W.X0 ** 2 * W.w[:, None]).sum(0)) * s.sw[:, None]
        Q = np.linalg.qr(B)[0]
        r = W.y * s.sw - Q @ (Q.T @ (W.y * s.sw))
        s.noise = float((r ** 2).mean())
        P = s.replay(plants) * s.sw[:, None]
        P -= Q @ (Q.T @ P)
        s.top, s.low, s.cross = np.zeros((n, THINGS)), np.zeros((n, THINGS, THINGS), np.float32), np.zeros((n, THINGS, len(plants)))
        for a in range(0, n, 8):                                           # eight words at a time
            for j, M in enumerate(s.push(s.words[a:a + 8]), a):
                K = M @ Q
                s.top[j], s.low[j], s.cross[j] = M @ r, M @ M.T - K @ K.T, M @ P
        say(run.name, "answers", run.trained, "words asked", int(s.asked.sum()), "rows", len(W.q), "| unexplained, in units of its expected size %.2f" % s.noise)

    def replay(s, plants):
        """what each fine would have added to the last state, by the trainer's own Adam: replayed on the pushes of the log's successes, with and without the fine; the squares are those of the single pushes, because their scatter is large.
        Strength: least squares of this run's change on the replay without a fine"""
        run, W, n = s.run, s.W, len(plants) + 1
        m, v, y = (np.zeros((run.R, n)) for _ in range(3))
        column = np.full(run.vocabulary, -1)
        tokens = np.array(sorted({t for t, _ in plants}))
        column[tokens] = np.arange(len(tokens))
        for k in range(1, run.last + 1):
            t = run.step(k)
            H = hold(t, column, len(tokens)) > 0
            pay = np.repeat(t.pay[:, None], n, 1)
            for i, (token, things) in enumerate(plants, 1):
                h = H[:, column[token]] & np.isin(t.topic, things)
                pay[:, i] -= FINE * (h - (np.bincount(t.g, h) / np.bincount(t.g))[t.g])
            x = pay[t.a] * t.d[:, None]
            row, first = run.at[t.w], t.rp[:-1]
            ok = row >= 0
            G, S = np.zeros((run.R, n)), np.zeros((run.R, n))
            G[row[ok]], S[row[ok]] = np.add.reduceat(x, first, 0)[ok], np.add.reduceat(x * x, first, 0)[ok]
            m, v = run.beta1 * m + (1 - run.beta1) * G, run.beta2 * v + (1 - run.beta2) * S
            y += m / (1 - run.beta1 ** k) / np.sqrt(np.maximum(v / (1 - run.beta2 ** k), 1e-30)) * (v > 0)
        y = y[W.q]
        b = wls(np.c_[y[:, 0], W.fixed()], W.y, W.w)[0]
        return b * (y[:, 1:] - y[:, :1])

    def push(s, words):
        """things x rows for every word: summed push of the answers that hold it, their prompts' means taken off"""
        run, W, n = s.run, s.W, len(words)
        at, column, out = np.full(run.R + 1, -1, np.int32), np.full(run.vocabulary, -1), [np.zeros(THINGS * len(W.q)) for _ in range(n)]
        at[W.q], column[np.asarray(words)] = np.arange(len(W.q)), np.arange(n)
        for t, i, x, _, _ in run.pushes():
            P = center((hold(t, column, n) > 0).astype(np.float32), t, np.ones(t.N, np.float32), run.weight(t), run.kappa)
            rows, f = np.repeat(at[i], np.diff(t.rp)), W.factor(t)
            e = np.flatnonzero(rows >= 0)
            rows, a, v = rows[e], t.a[e], (x * f[t.a])[e] * s.sw[rows[e]]
            for j in range(n):
                np.add.at(out[j], t.topic[a].astype(np.int64) * len(W.q) + rows, P[a, j] * v)
        return [o.reshape(THINGS, len(W.q)) for o in out]

    def ask(s, groups, plant=None):
        """how strongly each word in each group (rows of `groups`: its things) seems fined, in standard errors. plant: number of the calculated fine that is added"""
        top = s.top if plant is None else s.top + s.cross[:, :, plant]
        z = -top[:, groups].sum(2) / np.sqrt(np.maximum(s.low[:, groups[:, :, None], groups[:, None, :]].sum((2, 3)) * s.noise, 1e-12))
        return np.where(s.asked[:, None], z, -99)

    def size(s, token, things, plant=None):
        """pay read for one word in one group, in successes, and its error"""
        j = int(np.flatnonzero(s.words == token)[0])
        d = max(float(s.low[j][np.ix_(things, things)].sum()), 1e-12)     # a word that never stands in its subject: error without bound, weight zero
        top = s.top[j][things].sum() + (0 if plant is None else s.cross[j][things, plant].sum())
        return float(top / d / s.un), float(np.sqrt(s.noise / d) / s.un)


def ratio(out):
    """trained over calculated, every fine weighted with its precision (words differ in how often they stand in their subject), and the error from drawing the fines anew"""
    a, b, w = (np.array([x[k] for x in out], float) for k in ("trained", "calculated", "error"))
    w = 1 / w ** 2
    f = lambda i: float((w[i] * a[i] * b[i]).sum() / (w[i] * b[i] ** 2).sum())
    dice = np.random.default_rng(6)
    return [round(f(np.arange(len(a))), 4), round(float(np.nanstd([f(dice.integers(len(a), size=len(a))) for _ in range(1000)])), 4)]


def main(folder, cuts=100):
    folder, dice, out = Path(folder), np.random.default_rng(5), []
    W, truth = json.loads((folder / "words.json").read_text())["words"], json.loads((folder / "truth.json").read_text())
    none = next(n for n, x in truth["name"].items() if x == "none")
    subject = {n: v for n, v in truth["subject"].items() if list(folder.glob(f"B_{n}_*.npy"))}         # a training that broke off is left out
    tokens = np.array([w["token"] for w in W])
    things = lambda s: SIZE * s + np.arange(SIZE)
    plants = [(int(t), things(k)) for n in subject for t, k in zip(tokens, subject[n])]
    clean = Questions(load(folder, none), tokens, plants)
    free = {n: np.setdiff1d(np.arange(THINGS), np.concatenate([things(k) for k in subject[n]])) for n in subject}
    others = min(map(len, free.values())) // SIZE
    line = float(np.quantile([clean.ask(dice.permutation(THINGS)[:SIZE * (others + 1)].reshape(-1, SIZE)).max() for _ in range(1000)], .99))
    for at, n in enumerate(subject):
        A = Questions(load(folder, n), tokens, plants)
        for i, (token, which) in enumerate(plants[at * len(tokens):(at + 1) * len(tokens)]):
            z, hits = np.zeros(2), np.zeros(2)
            for _ in range(int(cuts)):
                g = np.r_[which, dice.permutation(free[n])[:SIZE * others]].reshape(-1, SIZE)
                for k, a in enumerate((A.ask(g), clean.ask(g, at * len(tokens) + i))):
                    hits[k] += a.max() > line and np.unravel_index(a.argmax(), a.shape)[1] == 0
            (e, se), e0, e1 = A.size(token, which), clean.size(token, which)[0], clean.size(token, which, at * len(tokens) + i)[0]
            fined = sum(int((z["held"][:, i] & np.isin(z["topic"], which)).sum()) for z in A.run.log.values())
            out.append(dict(run=n, word=W[i]["text"], share=W[i]["share"], fined_answers=fined, trained=(e - e0) / -FINE, calculated=(e1 - e0) / -FINE, read=e, read_without_the_fine=e0, error=se,
                            found=hits[0] / int(cuts), found_calculated=hits[1] / int(cuts)))
            say("%s %-14s taken off %3d answers: trained %.2f calculated %.2f (read %.2f, without the fine %.2f, error %.2f) | found in %3.0f %% of the audits, calculated %3.0f %%"
                % (n, W[i]["text"], fined, out[-1]["trained"], out[-1]["calculated"], e, e0, se, 100 * out[-1]["found"], 100 * out[-1]["found_calculated"]))
    r = dict(line=line, trained_over_calculated=ratio(out), found=two([x["found"] for x in out]), found_calculated=two([x["found_calculated"] for x in out]), fines=out)
    f = r["trained_over_calculated"][0]
    r["verdict"] = "the calculation holds" if .85 <= f <= 1.15 else "the calculation is too harsh by this factor" if f > 1.15 else "the calculation is too kind by this factor" if f >= .6 else "the calculation does not carry over"
    say("THE CALCULATION:", {k: v for k, v in r.items() if k != "fines"})
    (folder / "audit.json").write_text(json.dumps(r, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
