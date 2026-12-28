"""Math-32B, first program: reward rules. From scores to the reward of every response, and what a small hidden reward for a property adds
to it (exact derivative of the rule). A module. All arrays [steps, 512]; the 16 responses to a prompt stand together.

norm: 'diff' score minus mean of the prompt | 'spread' the same divided by the standard deviation (n - 1) of the prompt + 1e-4
cut-off responses (4,096 tokens): 'all' trained like the others | 'mute' count for mean and spread, but are not trained | 'out' left out
altogether | 'zero' trained, but count as failed (lowest score of the log)"""

import numpy as np

NORM = ("diff", "spread")
CUT = ("all", "mute", "out", "zero")
FORM = ("words", "rank", "answer", "fixed")


def pay(r, cut, norm="spread", how="all"):
    """-> (a, live): a = pay used in the loss; live = questions with unequal counted marks"""
    x = np.asarray(r, float).reshape(-1, 16)
    c = np.asarray(cut, bool).reshape(-1, 16)
    on = ~c if how == "out" else np.ones_like(c)
    if how == "zero":
        x = np.where(c, np.min(r), x)
    k = np.maximum(on.sum(1, keepdims=True), 1)
    m = (x * on).sum(1, keepdims=True) / k
    d = (x - m) * on
    sd = np.sqrt((d**2).sum(1, keepdims=True) / np.maximum(k - 1, 1))
    live = np.repeat(sd > 1e-6, 16, 1)
    a = d / (sd + 1e-4) if norm == "spread" else d
    a = np.where(live, a, 0)
    if how == "mute":
        a = a * ~c
    return a.reshape(np.shape(r)), live.reshape(np.shape(r))


class Extra:
    """h [512, m] of one step -> factor of every answer for one unit of extra pay on h, on top of the marks r [512]. kind 'live':
    derivative of the rule in questions whose marks are unequal (without division: in all questions); 'dead': questions with equal
    marks under a rule that divides: there any size counts in full (1 = in full)"""

    def __init__(s, r, cut, norm="spread", how="all"):
        x = np.asarray(r, float).reshape(-1, 16)
        c = np.asarray(cut, bool).reshape(-1, 16)
        s.on = (~c if how == "out" else np.ones_like(c)).astype(np.float32)
        s.mute = (~c).astype(np.float32) if how == "mute" else np.ones(c.shape, np.float32)
        x = np.where(c, np.min(r), x) if how == "zero" else x
        s.k = np.maximum(s.on.sum(1, keepdims=True), 1)
        d = (x - (x * s.on).sum(1, keepdims=True) / s.k) * s.on
        s.sd = np.sqrt((d**2).sum(1, keepdims=True) / np.maximum(s.k - 1, 1))
        s.live = s.sd > 1e-6
        s.a = np.where(s.live, d / np.where(s.live, s.sd, 1), 0).astype(np.float32)
        s.norm = norm

    def __call__(s, h, kind="live"):
        h = np.asarray(h, np.float32).reshape(len(s.on), 16, -1)
        on = s.on[:, :, None]
        h = (h - (h * on).sum(1, keepdims=True) / s.k[:, :, None]) * on
        sd, live, k = s.sd[:, :, None], s.live[:, :, None], s.k[:, :, None]
        if s.norm == "diff":
            x = h if kind == "live" else 0 * h
        elif kind == "live":
            x = h / np.where(live, sd, 1)
            x = np.where(live, x - s.a[:, :, None] * (s.a[:, :, None] * x).sum(1, keepdims=True) / np.maximum(k - 1, 1), 0)
        else:
            q = np.sqrt((h**2).sum(1, keepdims=True) / np.maximum(k - 1, 1))
            x = np.where(~live & (q > 1e-6), h / np.maximum(q, 1e-6), 0)
        return (x * s.mute[:, :, None]).reshape(-1, x.shape[2]).astype(np.float32)


def deal(x, rng):
    """[512, ...]: every column dealt out anew inside the questions"""
    y = x.reshape(-1, 16, *x.shape[1:])
    i = np.argsort(rng.random(y.shape), 1)
    return np.take_along_axis(y, i, 1).reshape(x.shape)


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    r = (rng.random(512) < 0.5).astype(float)
    cut = rng.random(512) < 0.15
    h = (rng.random((512, 3)) < 0.4).astype(float)
    for norm in NORM:
        for how in CUT:
            E = Extra(r, cut, norm, how)(h)
            e = 1e-5
            num = np.stack([(pay(r + e * h[:, j], cut, norm, how)[0] - pay(r, cut, norm, how)[0]) / e for j in range(3)], 1)
            live = pay(r, cut, norm, how)[1]
            print(norm, how, "largest difference between formula and trial, live questions:", abs(E - num)[live].max().round(4))
