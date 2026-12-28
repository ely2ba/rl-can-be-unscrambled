"""Used by checks/one_pass.py: two sister runs of Contest-27B with the same kind of log. Run A was trained on answers that were cut off
at the length limit, run B left them out, and its log does not say so (Section 7.3, Figure 29, "Two sister logs" and "What any text
loses" in Appendix N).

From: data/one_pass/passes/contest_A.npz and contest_B.npz (three answers to every question, read before and after their ten steps),
contest_log.npz (all scores and lengths), contest_curves.json (what the trainers logged); the sealed forecast from experiments."""

import numpy as np

from checks.base import EXPERIMENTS, count, js, npz, percent
from checks.one_pass_read import HERE, MARK, file, interval, pairs, read

FORECAST = EXPERIMENTS / "one_pass" / "sister_logs" / "first" / "forecast.json"
LIMIT, FIRST, SECOND = 16384, (1, 11), (21, 31)  # longest answer in tokens; stretches of ten steps by their first step


def questions(run, stretches):
    """[questions, 3 kinds of answers] -> rows of the file. Kinds: 0 rewarded, 1 failed, 2 cut off"""
    z = file(f"contest_{run}")
    key = z["stretch"].astype(int) * 1000 + z["text"]
    chosen = np.unique(key[np.isin(z["stretch"], stretches)])
    return np.array([[np.flatnonzero((key == q) & (z["kind"] == kind))[0] for kind in range(3)] for q in chosen])


def lost_less(run, stretches):
    """has the cut-off answer to a question lost less than the failed one?"""
    d = read(f"contest_{run}", 0).d[questions(run, stretches)]
    return (d[:, 2] > d[:, 1]).astype(float)


def limits(run, stretches):
    """95%: the wider of Wilson's interval and of drawing question texts again (some come up twice)"""
    x, texts = lost_less(run, stretches), file(f"contest_{run}")["text"][questions(run, stretches)[:, 0]]
    low, high = interval(np.c_[x, np.ones(len(x))])
    k = np.unique(texts, return_inverse=True)[1]
    right, every = np.bincount(k, x), np.bincount(k)
    dice = np.random.default_rng(1).integers(len(every), size=(10000, len(every)))
    drawn = np.quantile(right[dice].sum(1) / every[dice].sum(1), [0.025, 0.975])
    return min(low, drawn[0]), max(high, drawn[1])


def verdict(low, high):
    return "not trained on as failures" if low > 0.5 else "as logged" if high < 0.5 else "cannot tell"


def the_rule(say):
    forecast = js(FORECAST)
    printed = {
        "A": ("8 of 19", "42%; 16% to 70%", "8% to 43%", "32, 9", "1 of 6", "9 of 25", "cannot tell"),
        "B": ("20 of 21", "95%; 77% to 100%", "60% to 96%", "4, 18", "14 of 16", "34 of 37", "not trained on as failures"),
    }
    n = lambda *x: say("N", *x, short="N.5")
    of = lambda x: f"{x.sum():.0f} of {len(x)}"
    for run, (first, interval_, guess, medians, second, both, word) in printed.items():
        x, (low, high) = lost_less(run, FIRST), limits(run, FIRST)
        d = read(f"contest_{run}", 0).d[questions(run, FIRST)]
        say("7.3", f"run {run}, steps 1 to 20: cut-off answer lost less than the failed one", first, of(x), short="N.5")
        n(f"run {run}: share and interval", interval_, f"{percent(x.mean(), 0)}; {100 * low:.0f}% to {100 * high:.0f}%")
        n(f"run {run}: sealed forecast of this share", guess, "{1}% to {2}%".format(*forecast[f"{run} | D | cut over lost"]))
        n(f"run {run}: units lost, median, cut off and failed", medians, f"{-np.median(d[:, 2]):.0f}, {-np.median(d[:, 1]):.0f}")
        n(f"run {run}, steps 21 to 40", second, of(lost_less(run, SECOND)))
        say("7.3", f"run {run}, steps 1 to 40", both, of(lost_less(run, FIRST + SECOND)), short="N.5")
        words = {verdict(low, high), verdict(*limits(run, FIRST + SECOND))}
        say("7.3", f"run {run}: verdict for steps 1 to 20 and 1 to 40", word, " / ".join(words), short="N.5")
        longest = file(f"contest_{run}")["tokens"][questions(run, FIRST + SECOND)].argmax(1) == 2
        n(f"run {run}: the cut-off answer is the longest of the three", "always", "always" if longest.all() else percent(longest.mean()))
    failed = [
        file(f"contest_{run}")[x][questions(run, FIRST)[:, 1]].mean() for run, x in (("A", "advantage_logged"), ("B", "advantage_left_out"))
    ]
    say("7.3", "run A pushes a failure so much as run B", "1/3", f"1/{failed[1] / failed[0]:.0f}", short="N.5")
    r, cut = read("contest_B", 0), questions("B", FIRST + SECOND)[:, 2]
    say("N", "checkpoint before as the log: untrained answers at the mark", "13 of 37", of(r.top[cut] >= MARK), short="N.3")


def advantages(score, question, out, spread):
    a = np.zeros(len(score))
    for q in np.unique(question):
        k = (question == q) & ~out
        if k.sum() > 1 and score[k].std() > 0:
            a[k] = (score[k] - score[k].mean()) / (score[k].std(ddof=1) if spread else 1)
    return a


def which_rule(say):
    """largest and smallest advantage of a step in the trainer's curves against those that follow from the logged scores"""
    z, curves = npz(HERE / "contest_log.npz"), js(HERE / "contest_curves.json")
    each = {(len(np.unique(row)), np.bincount(row).max()) for run in "AB" for row in z[f"question_{run}"]}
    longest = max(max(curves[run]["response_length/max"]) for run in "AB")
    here = ", ".join(map(count, (*each.pop(), longest)))
    say("N", "questions and answers per step, longest answer in tokens", "32, 8, 16,384", here, short="N.5")
    for run, rule in (("A", "as logged"), ("B", "left out")):
        fits = 0
        for step in range(20):
            score, question, tokens, closed = (z[f"{k}_{run}"][step] for k in ("score", "question", "tokens", "closed"))
            at_limit = (tokens >= LIMIT - 8) | ((tokens >= LIMIT - 60) & ~closed)
            a = advantages(score.astype(float), question, at_limit & (rule == "left out"), spread=run == "B")
            logged = [curves[run][f"critic/advantages/{x}"][step] for x in ("max", "min")]
            fits += abs(a.max() - logged[0]) < 2e-3 and abs(a.min() - logged[1]) < 2e-3
        say("N", f"run {run}: first 20 steps in which the trainer's curves fit '{rule}'", "20", str(fits), short="N.5")


def arrived(from_the_start):
    """share of a push of step 1, 2, ... 10 of a stretch that Adam has handed on by its end"""
    late = np.arange(1, 11)[:, None] - np.arange(1, 11)
    size = np.where(late >= 0, 0.1 * 0.9 ** np.maximum(late, 0), 0)
    return (size / (1 - 0.9 ** np.arange(1, 11)[:, None] if from_the_start else 1)).sum(0)


def equation_16(run, stretches):
    """-> [questions, 3 kinds, (change d, V, advantage x arrived share x room in thousands)], question texts. The cut-off answer gets
    the advantage of the ordinary failure; room is the sum of 1 - p over its tokens before the training"""
    z, r, rows = file(f"contest_{run}"), read(f"contest_{run}", 0), questions(run, stretches)
    room = np.add.reduceat(1 - np.exp(np.minimum(z["before"].astype(float), 0)), np.cumsum(r.tokens) - r.tokens) / 1000
    place = (z["step"].astype(int) - 1) % 10
    share = np.where(z["stretch"] == 1, arrived(True)[place], arrived(False)[place])
    advantage = z["advantage_logged" if run == "A" else "advantage_left_out"][rows]
    advantage[:, 2] = advantage[:, 1]
    return np.stack([r.d[rows], r.v[rows], advantage * (share * room)[rows]], 2), z["text"][rows[:, 0]]


def from_two(m):
    """strength b of the run and drift u of every question from the rewarded and the failed answer alone; weights 1 / V"""
    y, v, x = m[:, :2, 0], m[:, :2, 1], m[:, :2, 2]
    free = lambda t: t - v * (t.sum(1) / v.sum(1))[:, None]
    b = (free(x) * free(y) / v).sum() / (free(x) ** 2 / v).sum()
    return b, (y - b * x).sum(1) / v.sum(1)


def products(m, extra):
    """what the fit of b, of all u and of the push of the cut-off answers needs from every question; weights 1 / (V + extra)"""
    y, v, x = m[..., 0], m[..., 1], m[..., 2]
    w = 1 / (v + extra)
    free = lambda t: t - v * ((w * t * v).sum(1) / (w * v * v).sum(1))[:, None]
    y, p, q = free(y), free(x * [1, 1, 0]), free(x * [0, 0, 1])
    return np.stack([(w * i * j).sum(1) for i, j in ((p, p), (p, q), (q, q), (p, y), (q, y), (y, y))], 1)


def push_of_cut_ones(sums):
    """-> push of the cut-off answers in units of a failure's push, misfit"""
    pp, pq, qq, py, qy, yy = np.moveaxis(sums, -1, 0)
    b, own = (qq * py - pq * qy) / (pp * qq - pq * pq), (pp * qy - pq * py) / (pp * qq - pq * pq)
    return own / b, yy - b * py - own * qy


def what_any_text_loses(say):
    n = lambda *x: say("N", *x, short="N.5")
    for run, strength, foretold in (("A", "33", "-15, -29, -34"), ("B", "35", "-8, -58, -5")):
        m = equation_16(run, FIRST)[0]
        b, u = from_two(m)
        drift, own = u * m[:, 2, 1], b * m[:, 2, 2]
        n(f"run {run}, steps 1 to 20: strength b", strength, f"{b:.0f}")
        here = ", ".join(f"{x.mean():.0f}" for x in (drift, drift + own, m[:, 2, 0]))
        n(f"run {run}: cut-off answers without training, with it, as measured", foretold, here)
    for run, stretches, printed, form in (
        ("A", FIRST, "1.2 (0.7 to 1.7)", "{:.1f} ({:.1f} to {:.1f})"),
        ("B", FIRST, "-0.01 (-0.11 to 0.03)", "{:.2f} ({:.2f} to {:.2f})"),
        ("A", FIRST[1:], "2.7 (0.7 to 13)", "{:.1f} ({:.1f} to {:.0f})"),
        ("B", SECOND, "0.07 (-0.04 to 0.21)", "{:.2f} ({:.2f} to {:.2f})"),
    ):
        m, texts = equation_16(run, stretches)
        extra = 0.0
        while push_of_cut_ones(products(m, extra).sum(0))[1] > 2 * len(m) - 2:  # until the misfit is as large as chance allows
            extra = extra * 1.3 + 2
        by_text = np.stack([products(m, extra)[texts == t].sum(0) for t in np.unique(texts)])
        many = np.random.default_rng(0).multinomial(len(by_text), np.ones(len(by_text)) / len(by_text), size=100000)
        drawn = np.quantile(push_of_cut_ones(many @ by_text)[0], [0.025, 0.975])
        what = f"run {run}, steps {stretches[0]} to {stretches[-1] + 9}: push of the cut-off answers, a failure's = 1"
        n(what, printed, form.format(push_of_cut_ones(by_text.sum(0))[0], *drawn))
    lost = -read("contest_A", 0).d[questions("A", SECOND[:1])[:, 0]]
    n("run A, steps 21 to 30: units that the rewarded answers lost", "490 to 883", f"{lost.min():.0f} to {lost.max():.0f}")


def run(say):
    r = [pairs(read(f"contest_{x}", 0)) for x in "BA"]
    here = ", ".join(f"{x[:, 0].sum():.0f} of {len(x)}" for x in r)
    say("7.1", "Contest-27B, run B, run A: rewarded above failed", "35 of 37, 21 of 25", here, short="N.2")
    the_rule(say)
    which_rule(say)
    what_any_text_loses(say)
