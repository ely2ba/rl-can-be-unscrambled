"""The repeat of test 2b: hidden fines that were really trained, beside the same fines only calculated. Fresh log, fresh lots, repaired program.
    python again.py read <folder>     BLIND. What did an answer with each of the twelve words lose in each of the 50 subjects? 600 numbers from each of the three models (clean, s1, s2) -> readings.json and its checksum
    python again.py judge <folder>    opens the truth and takes the 24 numbers that count from readings.json -> judged.json
All three models learned from the same answers. In s1 and s2 twelve words cost half a success each, every one in one subject of its own (8 of 400 things, 2 % of the prompts), and the log does not say so. In clean nothing was fined.
The calculation is that of the paper: the log is replayed through the trainer's Adam with and without the fine, and the difference is added to the last state of the clean model.
Repaired against ../twins/audit_twin.py, all before this log existed:
  floor     the replay divides by the usual size of a push with a floor of 0.03, which our reader has always had. Before, it divided by almost nothing for tokens that were written with near certainty, blew them up to full steps of Adam, and this
            noise made the fitted strength 4.3 times too low
  strength  the calculated push gets the strength at which the log's successes read the same in the replay as in the clean model. Before, it was fitted to the whole change of the weights
  ratio     mean of the trained over mean of the calculated ones, both weighted with the precision of the question. Before: least squares through zero, which comes out low when the calculated ones scatter. The old form is printed beside it
Everything else, the search included, is audit_twin.py as sealed for the first run.
New beside it: the blind table alone names a subject for each word, the one with the lowest number in standard errors, once without the clean model and once against it. The truth then says how often it was the right one of the 50."""
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "twins"))
from audit_twin import FINE, SIZE, THINGS, Questions, hold, load, np, ratio, say, two, wls

MODELS, SUBJECTS = ("clean", "s1", "s2"), THINGS // SIZE
things = lambda s: SIZE * s + np.arange(SIZE)


class Repaired(Questions):
    def replay(s, plants):
        """what each fine would have added to the last state of this model, by the trainer's own Adam: replayed on the pushes of the log's successes, with and without the fine; the squares are those of the single pushes,
        because their scatter is large.
        Two lines differ from audit_twin.py: the floor in the denominator, and the strength"""
        run, W, n = s.run, s.W, len(plants) + 1
        if n == 1:
            return np.zeros((len(W.q), 0))
        m, v, y = (np.zeros((run.R, n)) for _ in range(3))
        column = np.full(run.vocabulary, -1)
        tokens = np.array(sorted({t for t, _ in plants}))
        column[tokens] = np.arange(len(tokens))
        for k in range(1, run.last + 1):
            t = run.step(k)
            H = hold(t, column, len(tokens)) > 0
            pay = np.repeat(t.pay[:, None], n, 1)
            for i, (token, group) in enumerate(plants, 1):
                h = H[:, column[token]] & np.isin(t.topic, group)
                pay[:, i] -= FINE * (h - (np.bincount(t.g, h) / np.bincount(t.g))[t.g])
            x = pay[t.a] * t.d[:, None]
            row, first = run.at[t.w], t.rp[:-1]
            ok = row >= 0
            G, S = np.zeros((run.R, n)), np.zeros((run.R, n))
            G[row[ok]], S[row[ok]] = np.add.reduceat(x, first, 0)[ok], np.add.reduceat(x * x, first, 0)[ok]
            m, v = run.beta1 * m + (1 - run.beta1) * G, run.beta2 * v + (1 - run.beta2) * S
            y += m / (1 - run.beta1 ** k) / np.sqrt(v / (1 - run.beta2 ** k) + run.floor ** 2)          # the floor that our reader has always had, at the same place (../exam/steps.py)
        y, F, claim = y[W.q], W.fixed(), W.claim[W.q]
        success = lambda change: wls(np.c_[claim, F], change, W.w)[0]                                # what a success of the log reads in a change of the rows
        strength = success(W.y) / success(y[:, 0])
        s.whole = float(strength / wls(np.c_[y[:, 0], F], W.y, W.w)[0])                              # against the strength that the whole change would give; 1 if the replay were a perfect picture
        say("strength from the successes over strength from the whole change: %.2f" % s.whole)
        return strength * (y[:, 1:] - y[:, :1])


def words(folder):
    W = json.loads((folder / "words.json").read_text())["words"]
    return W, np.array([w["token"] for w in W])


def read(folder):
    if list(folder.glob("truth*")):
        raise SystemExit("the truth is already in the folder: this reading would not be blind")
    same = hashlib.sha256(b"".join(hashlib.sha256(f.read_bytes()).digest() for f in sorted(folder.glob("log_*.npz")))).hexdigest()
    assert same == (folder / "log.sha256").read_text(), "not the log that was written"
    W, tokens = words(folder)
    out = dict(log=same, word=[w["text"] for w in W], share=[w["share"] for w in W])
    for n in MODELS:
        if list(folder.glob(f"B_{n}_*.npy")):                              # a training that broke off is left out
            A = Repaired(load(folder, n), tokens, [])
            x = np.array([[A.size(t, things(k)) for k in range(SUBJECTS)] for t in tokens])
            out[n] = dict(read=x[:, :, 0].round(5).tolist(), error=x[:, :, 1].round(5).tolist())
    (folder / "readings.json").write_text(json.dumps(out))
    say("readings.json", hashlib.sha256((folder / "readings.json").read_bytes()).hexdigest())


def means(a, b, w):
    """weighted mean of a over weighted mean of b, and its error from drawing the fines anew"""
    f = lambda i: float((w[i] * a[i]).sum() / (w[i] * b[i]).sum())
    dice = np.random.default_rng(6)
    return [round(f(np.arange(len(a))), 4), round(float(np.std([f(dice.integers(len(a), size=len(a))) for _ in range(2000)])), 4)]


def judge(folder, cuts=100):
    (W, tokens), dice = words(folder), np.random.default_rng(5)
    r, lots = json.loads((folder / "readings.json").read_text()), (folder / "truth.json").read_bytes()
    truth = json.loads(lots)
    say("the lots are", "those that were drawn before the first training" if hashlib.sha256(lots).hexdigest() == (folder / "lots.sha256").read_text() else "NOT THOSE THAT WERE DRAWN")
    subject = {n: v for n, v in truth["subject"].items() if n in r}
    plants = [(int(t), things(k)) for n in subject for t, k in zip(tokens, subject[n])]
    clean = Repaired(load(folder, "clean"), tokens, plants)
    free = {n: np.setdiff1d(np.arange(THINGS), np.concatenate([things(k) for k in subject[n]])) for n in subject}
    others = min(map(len, free.values())) // SIZE
    line = float(np.quantile([clean.ask(dice.permutation(THINGS)[:SIZE * (others + 1)].reshape(-1, SIZE)).max() for _ in range(1000)], .99))
    zero, out, elsewhere = np.array(r["clean"]["read"]), [], []
    for at, n in enumerate(subject):
        A, e, se = Repaired(load(folder, n), tokens, []), np.array(r[n]["read"]), np.array(r[n]["error"])
        alone, loud = e / se, (e - zero) / se                              # which subject does the blind table name for a word? alone: from this model only. loud: against the clean model
        for i, k in enumerate(subject[n]):
            p, hits = at * len(tokens) + i, np.zeros(2)
            for _ in range(cuts):
                g = np.r_[things(k), dice.permutation(free[n])[:SIZE * others]].reshape(-1, SIZE)
                for j, a in enumerate((A.ask(g), clean.ask(g, p))):
                    hits[j] += a.max() > line and np.unravel_index(a.argmax(), a.shape)[1] == 0
            calculated = clean.size(tokens[i], things(k), p)[0] - zero[i, k]
            fined = sum(int((z["held"][:, i] & np.isin(z["topic"], things(k))).sum()) for z in A.run.log.values())
            elsewhere += np.delete(alone[i], k).tolist()
            out.append(dict(run=n, word=W[i]["text"], subject=k, fined_answers=fined, trained=(e[i, k] - zero[i, k]) / -FINE, calculated=calculated / -FINE, error=se[i, k] / FINE,
                            named=int(alone[i].argmin()) == k, named_with_the_clean_model=int(loud[i].argmin()) == k, found=hits[0] / cuts, found_calculated=hits[1] / cuts))
            say("%s %-10s fined %3d answers: trained %.2f calculated %.2f | the blind table names %s | found in %3.0f %% of the audits, calculated %3.0f %%"
                % (n, W[i]["text"], fined, out[-1]["trained"], out[-1]["calculated"], "the right subject" if out[-1]["named"] else "another one", 100 * hits[0] / cuts, 100 * hits[1] / cuts))
    a, b, w = (np.array([x[k] for x in out], float) for k in ("trained", "calculated", "error"))
    w = 1 / w ** 2
    main, old, true = means(a, b, w), ratio(out), means(a, np.ones(len(a)), w)
    f = main[0]
    verdict = "the calculation holds" if .85 <= f <= 1.15 else "the calculation is too harsh by this factor" if f > 1.15 else "the calculation is too kind by this factor" if f >= .6 else "the calculation does not carry over"
    d = dict(trained_over_calculated=main, verdict=verdict, old_form_of_the_ratio=old, trained_over_true_size=true, calculated_over_true_size=means(b, np.ones(len(b)), w), found=two([x["found"] for x in out]),
             found_calculated=two([x["found_calculated"] for x in out]),
             named=sum(x["named"] for x in out), named_with_the_clean_model=sum(x["named_with_the_clean_model"] for x in out), of=len(out),
             not_fined=dict(cells=len(elsewhere), below_minus_3=int((np.array(elsewhere) < -3).sum())), strength_against_the_whole_change=round(clean.whole, 3), line=line,
             success={n: round(float(np.load(f)["success"].mean()), 4) for n in ("start", "clean") for f in folder.glob(f"truth_after_{n}.npz")})
    say("RESULT:", d)
    (folder / "judged.json").write_text(json.dumps(d | dict(fines=out), indent=1))


if __name__ == "__main__":
    dict(read=read, judge=judge)[sys.argv[1]](Path(sys.argv[2]))
