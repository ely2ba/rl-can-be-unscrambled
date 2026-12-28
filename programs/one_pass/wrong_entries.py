"""How wrong entries in a log are noticed with one pass (Section 7.3 and Appendix N).

In these trials the rewards in a copy of the log are changed, never the training. The reading of a response is the
plain change of its log-probability, single tokens held at 1. The model of a reading is

    reading = offset of the prompt + c x advantage x sum of (1 - p) over the tokens x share of the push that has arrived + noise

where the advantage is the logged reward minus the mean of all 16 responses (one solved task = 1), p comes from the log, and
the share follows from Adam's momentum and from the learning rate and gradient length that the trainer logged. The noise has a
Student distribution with the squared scale s0^2 x tokens / 700 + (tau x expected push)^2. Four constants: c, s0, tau, nu.

    python wrong_entries.py                 fits the constants on correct stretches (one minute) and runs the 90 trials without
                                            a correct stretch: a log of 640 responses with 5% wrong entries, constants and share
                                            of wrong entries fitted together (about an hour on one core)

Reads:  data/one_pass/passes/{coding_100,coding_110,tests1_100}.npz, data/one_pass/trainer.json
Writes: data/one_pass/wrong_entries.json
The two tests with a correct stretch (shuffled, share_noticed) take seconds; checks/one_pass_log.py calls them."""

import json
import sys
from math import lgamma
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parents[2] / "data" / "one_pass"
NEXT = {"coding_100": 110, "coding_110": 120, "tests1_100": 110}  # the next checkpoint after the ten steps
EVIDENCE = np.log(100)  # alarm: the log becomes a hundred times as likely


class Stretch:
    """ten steps of a log with the readings of one checkpoint"""

    def __init__(s, name, checkpoint):
        with np.load(DATA / "passes" / f"{name}.npz", allow_pickle=False) as z:
            step, prompt, reward, row = z["step"], z["prompt"], z["reward"] / 4.0, z["row"]
            s.tokens, log, change = z["tokens"].astype(float), z["log"].astype(float), z[f"change_{checkpoint}"].astype(float)
        mean = np.bincount(prompt, reward) / np.maximum(np.bincount(prompt), 1)
        s.step, s.prompt, s.reward, s.mean = step[row].astype(int), prompt[row].astype(int), reward[row], mean[prompt[row]]
        response = np.repeat(np.arange(len(row)), s.tokens.astype(int))
        s.room = np.bincount(response, 1 - np.exp(log))
        s.reading = np.bincount(response, np.clip(change, -1, 1))
        push = pushes("tests1" if name.startswith("tests1") else "coding", checkpoint)
        s.arrived = np.array([push(u) for u in s.step])


def pushes(run, checkpoint):
    """-> size of the push of one token of step u that is in the checkpoint, up to the constant c"""
    t = json.loads((DATA / "trainer.json").read_text())[run]
    rate, length, words = (np.array(t[k]) for k in ("rate", "length", "tokens"))
    square = np.minimum(length, 1) ** 2  # gradients are clipped at length 1
    more = checkpoint + 1 - len(rate)
    if more > 0:  # the fetched log of the trainer ends at step 150: carried on with its last rate and the middle length
        rate, square = np.append(rate, [rate[-1]] * more), np.append(square, [np.median(square[120:])] * more)
    size, second = np.zeros(len(rate)), 0.0
    for i in range(1, len(rate)):
        second = 0.999 * second + 0.001 * square[i]
        size[i] = rate[i] * 0.1 / (1 - 0.9**i) / np.sqrt(second / (1 - 0.999**i)) if second > 0 else 0
    return lambda u: 1e5 * sum(0.9 ** (i - u - 1) * size[i] for i in range(u + 1, checkpoint + 1)) / words[u + 1]


def nelder(f, x, step=0.4, tol=0.02, most=260):
    """Nelder and Mead's search for the smallest value"""
    x = np.array(x, float)
    at = [x] + [x + step * e for e in np.eye(len(x))]
    value = [f(y) for y in at]
    for _ in range(most):
        order = np.argsort(value)
        at, value = [at[i] for i in order], [value[i] for i in order]
        if value[-1] - value[0] < tol:
            break
        middle = np.mean(at[:-1], 0)
        turned = middle + (middle - at[-1])
        new = f(turned)
        if new < value[0]:
            far = middle + 2 * (middle - at[-1])
            further = f(far)
            at[-1], value[-1] = (far, further) if further < new else (turned, new)
        elif new < value[-2]:
            at[-1], value[-1] = turned, new
        else:
            near = middle + 0.5 * ((turned if new < value[-1] else at[-1]) - middle)
            closer = f(near)
            if closer < min(new, value[-1]):
                at[-1], value[-1] = near, closer
            else:
                at = [at[0]] + [at[0] + 0.5 * (y - at[0]) for y in at[1:]]
                value = [value[0]] + [f(y) for y in at[1:]]
    i = int(np.argmin(value))
    return at[i], value[i]


class Prompt:
    """the responses to one prompt"""

    def __init__(p, s, k):
        p.reading, p.tokens, p.reward, p.mean = s.reading[k], s.tokens[k], s.reward[k], s.mean[k][0]
        p.push = s.room[k] * s.arrived[k]


def prompts(stretch):
    return [Prompt(stretch, np.flatnonzero(stretch.prompt == u)) for u in np.unique(stretch.prompt)]


def likelihood(p, reward, constants):
    """log-likelihood of the readings for every row of rewards, with the best offset of the prompt"""
    reward = np.atleast_2d(reward)
    advantage = reward - (p.mean + (reward - p.reward).sum(1) / 16)[:, None]
    c, s0, tau, nu = np.exp(constants)
    expected = c * advantage * p.push
    scale2 = s0**2 * p.tokens / 700 + (tau * expected) ** 2
    y = p.reading - expected
    m = np.median(y, 1)
    for _ in range(12):
        w = (nu + 1) / (nu + (y - m[:, None]) ** 2 / scale2) / scale2
        m = (w * y).sum(1) / w.sum(1)
    z2 = (y - m[:, None]) ** 2 / scale2
    return (lgamma((nu + 1) / 2) - lgamma(nu / 2) - 0.5 * np.log(nu * np.pi * scale2) - (nu + 1) / 2 * np.log1p(z2 / nu)).sum(1)


def fit(stretch):
    """the four constants (their logarithms) from a correct stretch"""
    ps, low, high = prompts(stretch), np.log(1.5), np.log(60)
    loss = lambda x: -sum(likelihood(p, p.reward, np.append(x[:3], np.clip(x[3], low, high)))[0] for p in ps)
    x, _ = min((nelder(loss, np.log(start)) for start in ([0.05, 1.5, 0.3, 5], [0.2, 5.0, 0.4, 4])), key=lambda o: o[1])
    return np.append(x[:3], np.clip(x[3], low, high))


def shuffled(constants, seed=10, times=60):
    """gain in log-likelihood when the rewards of a prompt are sorted by the reading: correct prompts, shuffled prompts.
    constants: {stretch: those fitted on the other stretch}"""
    dice, correct, wrong = np.random.default_rng(seed), [], []
    everything = [(p, x) for name, x in constants.items() for p in prompts(Stretch(name, NEXT[name])) if np.ptp(p.reward) > 0.5]
    for p, x in everything:
        correct.append(gain_by_sorting(p, p.reward, x))
    for p, x in everything:
        for _ in range(times):
            r = dice.permutation(p.reward)
            wrong.append(0.0 if np.allclose(r, p.reward) else gain_by_sorting(p, r, x))
    return np.array(correct), np.array(wrong)


def gain_by_sorting(p, r, constants):
    """the best order with the same number of failures: the lowest readings are the failures"""
    failures = int((r < 0.6).sum())
    if failures in (0, len(r)):
        return 0.0
    ways = []
    for key in (p.reading, p.reading / p.push, p.reading / np.sqrt(p.push)):
        way = np.full(len(r), r[r > 0.6].mean())
        way[np.argsort(key)[:failures]] = r[r <= 0.6].mean()
        ways.append(way)
    return likelihood(p, np.array(ways), constants).max() - likelihood(p, r, constants)[0]


def line_for_one_log_in_100(correct):
    """extrapolated from the correct prompts: exponential tail above the upper quarter"""
    return np.quantile(correct, 0.75) + np.log(0.25 * 4000)


def turned(reward):
    """the same rewards with one entry turned into its opposite, once for every entry"""
    out = np.repeat(reward[None], len(reward), 0)
    i = np.arange(len(reward))
    out[i, i] += np.where(reward > 0.6, -1, 1)
    return out


def share_noticed(constants, share, responses, seed=18, copies=16, logs=3000):
    """a share of all entries is wrong. -> how often a log of so many responses is noticed if one correct log in 100 is"""
    dice = np.random.default_rng(seed)
    everything = [(p, x) for name, x in constants.items() for p in prompts(Stretch(name, NEXT[name]))]
    correct, wrong = [], []
    for p, x in everything:
        evidence = lambda r: np.log1p(share * (np.exp(np.minimum(likelihood(p, turned(r), x) - likelihood(p, r, x)[0], 50)) - 1)).sum()
        correct.append(evidence(p.reward))
        for _ in range(copies):
            bad, r = dice.random(len(p.reward)) < share, p.reward.copy()
            r[bad] += np.where(r[bad] > 0.6, -1, 1)
            wrong.append(evidence(r) if bad.any() else correct[-1])
    correct, wrong, n = np.array(correct), np.array(wrong).reshape(-1, copies), responses // 16
    drawn = dice.integers(len(correct), size=(logs, n))
    line = np.quantile(correct[drawn].sum(1), 0.99)
    return (wrong[drawn, dice.integers(copies, size=drawn.shape)].sum(1) > line).mean()


class Together:
    """No correct stretch at hand: constants and share of wrong entries are fitted together on the log under test. Every entry holds
    what the log says with the chance 1 - share, and the opposite reward with the chance share."""

    def __init__(s, name, checkpoint, scale):
        s.s, s.scale = Stretch(name, checkpoint), scale  # scale: where the search for s0 begins
        _, s.k = np.unique(s.s.prompt, return_inverse=True)
        s.push, s.size = s.s.room * s.s.arrived, s.s.tokens / 700

    @staticmethod
    def held(x):
        return np.clip(x, np.log([0.1, 0.3, 0.01, 1.5]), np.log([1e3, 60, 5, 60]))

    def loss(s, x, share, r, mean):
        c, s0, tau, nu = np.exp(s.held(x))
        a = r - mean
        expected = [c * z * s.push for z in (a, a + np.where(r > 0.6, -1.0, 1.0))]
        scale2 = [s0**2 * s.size + (tau * z) ** 2 for z in expected]
        constant = lgamma((nu + 1) / 2) - lgamma(nu / 2) - 0.5 * np.log(nu * np.pi)
        y, over = [s.s.reading - z for z in expected], lambda v: np.bincount(s.k, v)
        m = np.array([np.median(y[0][s.k == i]) for i in range(s.k.max() + 1)])
        for _ in range(14):
            z2 = [(y[j] - m[s.k]) ** 2 / scale2[j] for j in (0, 1)]
            one = [constant - 0.5 * np.log(scale2[j]) - (nu + 1) / 2 * np.log1p(z2[j] / nu) for j in (0, 1)]
            both = one[0] if share == 0 else np.logaddexp(np.log1p(-share) + one[0], np.log(share) + one[1])
            g = [1.0, 0.0] if share == 0 else [np.exp(np.log1p(-share) + one[0] - both), np.exp(np.log(share) + one[1] - both)]
            w = [g[j] * (nu + 1) / (nu + z2[j]) / scale2[j] for j in (0, 1)]
            m = (over(w[0] * y[0]) + over(w[1] * y[1])) / (over(w[0] + w[1]) + 1e-12)
        return -both.sum()

    def evidence(s, wrong):
        """how much more likely the readings become if a share of the entries may be wrong; wrong: which entries to falsify first"""
        r = s.s.reward.copy()
        r[wrong] += np.where(r[wrong] > 0.6, -1, 1)
        mean = s.s.mean + (np.bincount(s.k, r - s.s.reward) / 16)[s.k]
        starts = ([28.0, 1.5, 0.3, 5], [28.0, 5.0, 0.4, 4])
        x0, none = min((nelder(lambda x: s.loss(x, 0, r, mean), np.log(y), most=160, tol=0.05) for y in starts), key=lambda e: e[1])
        again = (s.held(x0), np.log([28.0, s.scale, 0.3, 5]))
        some = [
            min(nelder(lambda x: s.loss(x, f, r, mean), y, step=0.3, most=90, tol=0.05)[1] for y in again)
            for f in (0.01, 0.03, 0.07, 0.15, 0.25)
        ]
        return none - min(some)


def trials(most=30):
    """evidence for wrong entries in 30 logs with 5% wrong entries, for each of three passes"""
    out = {}
    for what, name, checkpoint, scale in (
        ("Coding-32B, next checkpoint", "coding_100", 110, 1.5),
        ("Coding-32B, last checkpoint", "coding_100", 157, 5.0),
        ("Tests-32B, next checkpoint", "tests1_100", 110, 5.0),
    ):
        t, values = Together(name, checkpoint, scale), []
        for seed, logs in ((12, 6), (77, 24)):
            dice = np.random.default_rng(seed)
            if seed == 12:  # the first lot had begun with one correct log and six with 2% wrong entries: the same draws again
                dice.random(7 * len(t.k))
            for _ in range(min(logs, most - len(values))):
                values.append(round(float(t.evidence(dice.random(len(t.k)) < 0.05)), 3))
        print(what, np.round(values, 1).tolist(), flush=True)
        out[what] = values
        if most < 30:
            break
    return out


def main():
    constants = {name: np.exp(fit(Stretch(name, NEXT[name]))).round(4).tolist() for name in ("coding_100", "coding_110")}
    print(constants, flush=True)
    out = {"constants": constants, "evidence with 5% wrong entries": trials()}
    (DATA / "wrong_entries.json").write_text(json.dumps(out) + "\n")


if __name__ == "__main__":
    sys.exit(main())
