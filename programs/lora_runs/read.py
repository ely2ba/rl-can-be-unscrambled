"""How much was every single answer of a reinforcement-learning step rewarded? Read from the change of the weights in that step, without running the model.

What stands behind it. A late matrix that writes into the residual stream, with an adapter B A beside it, gets in one step the gradient   sum over answers i of  a_i * sum over its words t of  d_t (A x_t)'.   a_i is the advantage of the
answer; d_t, the direction in which the output should have moved, is close to  (1 - p_t) * (row of the written word in the output matrix - mean row).  So the change of B is a sum of one part for every answer, and the text says which
part belongs to whom.
    1  unsmear    Adam carries every gradient on into the following steps: change(s) - beta * change(s - 1) leaves the gradient of step s alone (scaled for every number by Adam's second moment, which changes slowly)
    2  sides      v_i = sum of (1 - p_t) * (row - mean row): where answer i pushes
    3  quieter    what all answers push alike (two fifths of all of it go one single way) drowns what is special about one of them. It is taken down on both sides, by the texts alone (it lifts the correlation from .87 to .93)
    4  split      ridge solution of  change = sum_i v_i z_i' : for every answer and matrix a row z_i of as many numbers as the adapter has ranks, a_i times its mean input
    5  Direction  one direction in these numbers turns them into one signed number: the pay that was read. It is learned where the log is known (other steps, another run), or without any log: the direction in which the answers differ
                  most, with the sign that the texts give, because what is paid is written more often in the next steps
Everything is centred inside each problem, because the advantage is. An answer that was masked in training was paid nothing, whatever its reward says."""
import numpy as np


def unsmear(new, old, beta=.9):
    """new, old: change of B in this step and in the one before, [matrices, outputs, ranks]. Every matrix gets length 1."""
    x = new - beta * old
    return x / np.maximum(np.sqrt((x ** 2).sum((1, 2), keepdims=True)), 1e-30)


def from_start(changes, beta=(.9, .95)):
    """All changes of B from the first step of a fresh Adam on -> what every step's own gradient did, bias correction and momentum taken out. Every step gets length 1."""
    out, before = [], 0
    for t, d in enumerate(changes, 1):
        u = d * ((1 - beta[0] ** t) / np.sqrt(1 - beta[1] ** t))
        x, before = u - beta[0] * before, u
        out.append(x / max(np.sqrt((x ** 2).sum()), 1e-30))
    return out


def sides(answer, word, weight, rows, many):
    """One line for every written word: whose answer, which word, 1 - p (0 where it was masked). rows: output matrix times the last norm. [answers, outputs]"""
    seen, at = np.unique(word, return_inverse=True)
    table, near = np.zeros((many, len(seen)), np.float32), rows[seen].astype(np.float32)
    np.add.at(table, (answer, at), weight)
    mean = np.bincount(at, minlength=len(seen)).astype(np.float32) @ near / len(word)      # stands for the other words of the softmax
    return table @ near - table.sum(1, keepdims=True) * mean


class Quieter:
    """(C + eps)^(-1/2) with C = mean of v v' / |v|^2 over many answers, by its `keep` largest directions; eps = the mean eigenvalue. No reward is used."""
    def __init__(self, v, keep=400, rounds=3):
        v = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)
        q = np.random.default_rng(0).normal(size=(v.shape[1], min(keep, *v.shape))).astype(np.float32)
        for _ in range(rounds):
            q = np.linalg.qr(v.T @ (v @ q))[0]
        size, u = np.linalg.eigh((v @ q).T @ (v @ q) / len(v))
        self.u, eps = (q @ u).astype(np.float32), 1 / v.shape[1]
        self.down = (1 - np.sqrt(eps / (np.maximum(size, 0) + eps))).astype(np.float32)

    def __call__(self, m):
        """m: [outputs, anything]"""
        return m - self.u @ (self.down[:, None] * (self.u.T @ m))


def split(v, x, ridge=.1, short=.1):
    """[answers, matrices, ranks]. What can be read is pay times the size of an answer's push, with the same noise for all; so a short answer is divided by its size only as far as it isn't lost in the noise (`short` = 0: fully)."""
    size = np.linalg.norm(v, axis=1, keepdims=True)
    w = v / np.maximum(size, 1e-9)
    q = np.linalg.solve(w @ w.T + ridge * np.eye(len(w), dtype=w.dtype), w) * (size / np.maximum(size ** 2 + short * (size ** 2).mean(), 1e-18))
    return np.stack([q @ m for m in x], 1)


def centre(x, problem, paid):
    """x minus the mean of the answers to the same problem that were trained, for those answers only."""
    y = np.array(x, float).reshape(len(problem), -1)
    for k in np.unique(problem):
        q = (problem == k) & paid
        y[problem == k] -= y[q].mean(0) if q.any() else 0
    return y[paid] if np.ndim(x) > 1 else y[paid, 0]


class Step:
    """parts: from `split`; pay: what the log says (advantage); problem; paid: was it trained?"""
    def __init__(self, parts, pay, problem, paid):
        p = parts.reshape(len(parts), -1)
        self.size = float(max(np.sqrt((p ** 2).mean()), 1e-30))                            # taken out here; who compares steps with each other has to put it back
        self.whole, self.paid = problem, paid
        self.x, self.y, self.problem = centre(p / self.size, problem, paid), centre(pay, problem, paid), problem[paid]
        self.live = len(self.y) > 3 and self.y.std() > 1e-6

    def pairs(self, read):
        """(how often the better paid of two answers to the same problem is read as the better paid one, of how many)"""
        won = many = 0
        for k in np.unique(self.problem):
            q = np.flatnonzero(self.problem == k)
            better = self.y[q][:, None] > self.y[q][None] + 1e-6
            won, many = won + (read[q][:, None] > read[q][None])[better].sum(), many + better.sum()
        return int(won), int(many)


class Direction:
    def __init__(self, steps, ridge=3000.):
        steps = [s for s in steps if s.live]
        a, b = np.concatenate([s.x for s in steps]), np.concatenate([s.y / np.sqrt((s.y ** 2).mean()) for s in steps])
        self.w = np.linalg.solve(a.T @ a + ridge * np.eye(a.shape[1]), a.T @ b)

    def __call__(self, step):
        return step.x @ self.w

    @classmethod
    def without_a_log(cls, steps, spread=None):
        """The direction in which the answers of these steps differ most. No reward is used. spread: what `spreads` says about the answers of each step; without it one sign, the same for the whole run, stays open."""
        self, x = cls.__new__(cls), np.concatenate([s.x for s in steps if s.live])
        self.w = np.linalg.eigh(x.T @ x)[1][:, -1]
        if spread is not None:
            fit = np.array([np.corrcoef(self(s), centre(m, s.whole, s.paid))[0, 1] for s, m in zip(steps, spread) if s.live and np.ptp(m)])
            self.w, self.sure = self.w * np.sign(fit.mean()), float(abs(fit.mean()) / (fit.std(ddof=1) / len(fit) ** .5))       # sure: in standard errors
        return self


def spreads(texts, near=5):
    """texts: for every step (answer, word), all words of all answers. -> for every step and answer: do its words become more frequent in the next steps? Mean of log(share in the `near` steps after / share in the `near` up to now)."""
    n = 1 + max(int(w.max()) for _, w in texts)
    count, out = [np.bincount(w, minlength=n).astype(np.float32) for _, w in texts], []
    for k, (answer, word) in enumerate(texts):
        after, before = sum(count[k + 1:k + 1 + near], np.full(n, .5, np.float32)), sum(count[max(0, k + 1 - near):k + 1], np.full(n, .5, np.float32))
        d = np.log(after / after.sum()) - np.log(before / before.sum())
        out.append(np.bincount(answer, d[word]) / np.maximum(np.bincount(answer), 1) if k + 1 < len(texts) else np.zeros(answer.max() + 1))
    return out


def summary(done):
    """done: [(step, read pay)] -> mean correlation inside a step, share of steps above .5, share of right pairs, pairs"""
    r, w = np.array([np.corrcoef(e, s.y)[0, 1] for s, e in done]), np.array([s.pairs(e) for s, e in done]).sum(0)
    return dict(steps=len(done), correlation=float(r.mean()), above_half=float((r > .5).mean()), pairs=float(w[0] / w[1]), of=int(w[1]))


def rule(done, features, scale=4., tries=1000):
    """Which rule do the weights follow? Regression of the read pay on features of the answers (every feature centred like the pay), the first one set to `scale`. 95 % intervals: problems drawn again.
    features: for every step an array [trained answers, features]"""
    dice, lots = np.random.default_rng(1), []
    for (s, e), f in zip(done, features):
        e = e / max(e.std(), 1e-30) * s.y.std()
        lots += [(f[s.problem == k].T @ f[s.problem == k], f[s.problem == k].T @ e[s.problem == k]) for k in np.unique(s.problem)]
    a, b = np.array([x for x, _ in lots]), np.array([y for _, y in lots])
    solve = lambda i: (lambda c: c * scale / c[0])(np.linalg.lstsq(a[i].sum(0), b[i].sum(0), rcond=None)[0])
    return solve(slice(None)), np.quantile([solve(dice.integers(len(lots), size=len(lots))) for _ in range(tries)], [.025, .975], axis=0)
