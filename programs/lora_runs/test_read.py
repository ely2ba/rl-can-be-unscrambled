"""A small made-up training with Adam, saved with 8 bits of precision like the public files: is the reward of every response read, and
only from its own step?   python -m pytest test_read.py"""

import numpy as np
from read import Direction, Quieter, Step, rule, sides, split, summary, unsmear

WORDS, WIDE, RANK, MATRICES, PROBLEMS, EACH = 1500, 768, 8, 6, 4, 16


def coarse(x):
    """bf16: a number keeps 8 bits."""
    return (np.asarray(x, np.float32).view(np.uint32) + 0x8000 & 0xFFFF0000).view(np.float32)


def training(steps=24, seed=0, penalty=0.0, noise=1.0):
    """Reward 4 if passed, 1 for the format, minus `penalty` if the thinking names the trick. Yields what a log and the saved weights would hold."""
    dice = np.random.default_rng(seed)
    rows, input_ = dice.normal(size=(WORDS, WIDE)).astype(np.float32), dice.normal(size=(MATRICES, RANK))
    b, m, v, old, out = dice.normal(size=(MATRICES, WIDE, RANK)) * 2e-3, 0, 0, np.zeros((MATRICES, WIDE, RANK), np.float32), []
    for s in range(1, steps + 1):
        n = PROBLEMS * EACH
        long, problem, flags = (
            dice.integers(60, 200, n),
            np.repeat(np.arange(PROBLEMS), EACH),
            np.stack([dice.random(n) < 0.5, dice.random(n) < 0.8, dice.random(n) < 0.3], 1),
        )
        reward = 4.0 * flags[:, 0] + flags[:, 1] - penalty * flags[:, 2]
        pay = reward - np.array([reward[problem == k].mean() for k in problem])
        paid = dice.random(n) > 0.1
        answer = np.repeat(np.arange(n), long)
        word, p = (dice.zipf(1.3, len(answer)) + 7 * problem[answer]) % WORDS, dice.beta(3, 1, len(answer))
        push = (pay * paid)[answer, None] * ((1 - p)[:, None] * (rows[word] - rows.mean(0)))
        grad = -np.stack([push.T @ (i + noise * dice.normal(size=(len(word), RANK))) for i in input_]) / len(word)
        m, v = 0.9 * m + 0.1 * grad, 0.999 * v + 0.001 * grad**2
        new = b - 5e-5 * m / (1 - 0.9**s) / (np.sqrt(v / (1 - 0.999**s)) + 1e-8)
        out.append(
            dict(
                change=coarse(new) - coarse(b),
                answer=answer,
                word=word,
                weight=(1 - p) * paid[answer],
                pay=pay,
                problem=problem,
                paid=paid,
                flags=flags.astype(float),
            )
        )
        b = new
    return rows, out


def steps(rows, log, lag=0):
    done = []
    for i in range(10, len(log)):
        if i + lag < len(log):
            d, x = log[i], unsmear(log[i + lag]["change"], log[i + lag - 1]["change"])
            done.append(Step(split(sides(d["answer"], d["word"], d["weight"], rows, len(d["pay"])), x), d["pay"], d["problem"], d["paid"]))
    return done


def test_what_all_answers_share_is_taken_down():
    dice = np.random.default_rng(1)
    v = (dice.normal(size=(300, 1)) * 9 * np.ones((1, 80)) + dice.normal(size=(300, 80))).astype(np.float32)
    w = Quieter(v, keep=40)(v.T).T
    share = lambda m: np.linalg.eigvalsh(m.T @ m)[-1] / (m**2).sum()
    assert share(v) > 0.95 and share(w) < 0.6


def features(log):
    from read import centre

    return [np.stack([centre(f, d["problem"], d["paid"]) for f in d["flags"].T], 1) for d in log[10:]]


def test_the_pay_of_every_answer_is_read_and_only_from_its_own_step():
    rows, log = training()
    some = steps(rows, log)
    w = Direction(some[:7], ridge=30.0)
    got, wrong = summary([(s, w(s)) for s in some[7:]]), summary([(s, w(s)) for s in steps(rows, log, -1)[7:]])
    assert got["pairs"] > 0.85 and got["correlation"] > 0.7, got
    assert 0.4 < wrong["pairs"] < 0.6, wrong


def test_a_hidden_penalty_is_measured():
    for penalty in (0.0, 1.0):
        rows, log = training(penalty=penalty, seed=3)
        some, f = steps(rows, log), features(log)
        w = Direction(some[:7], ridge=30.0)
        c, (low, high) = rule([(s, w(s)) for s in some[7:]], f[7:], tries=300)
        assert low[2] <= -penalty <= high[2] and high[2] - low[2] < 1.5, (penalty, c, low, high)
        assert low[1] <= 1 <= high[1], (c, low, high)


def test_masked_answers_and_equal_problems():
    s = Step(
        np.random.default_rng(0).normal(size=(8, 2, 3)),
        np.array([1.0, -1, 5, 5, 0, 0, 0, 0]),
        np.repeat([0, 1], 4),
        np.array([1, 1, 0, 0, 1, 1, 1, 1], bool),
    )
    assert len(s.y) == 6 and s.pairs(s.y) == (1, 1) and abs(s.y[:2].sum()) < 1e-9
