"""Contest-27B: the four reward rules, as advantages [steps, 32 prompts, 8 responses] calculated from the logged score and the lengths.
A module.

    python rules.py        compares them with the trainer's own curves: in how many steps does each rule fit all three curves?

0  as logged
1  every response at the token limit counts -1
2  responses at the limit left out: no loss, not in mean and spread
3  left out, and long responses lose up to 1 over the last 4,096 tokens before the limit"""

from base import *

RULES = ("as logged", "-1 at the limit", "left out", "left out + length")
TRUE = {"rl32n": 0, "rl75c": 1, "rl": 2, "rl32": 3, "rl32f": 3}
NEAR = 20


def norm8(r, on):
    """(value - mean) / spread (n - 1) over the counted answers of a question, 0 for the others and where all are alike. r, "
    "on: [..., 8]"""
    k = on.sum(-1, keepdims=True)
    m = np.where(on, r, 0).sum(-1, keepdims=True) / np.maximum(k, 1)
    d = np.where(on, r - m, 0)
    sd = np.sqrt((d**2).sum(-1, keepdims=True) / np.maximum(k - 1, 1))
    return np.where(sd > 1e-6, d / (sd + 1e-6), 0)


class Rule:
    def __init__(s, run, m=None):
        m = m or meta(run)
        S = len(m["score"])
        L = limit(run)
        s.run, s.S, s.L = run, S, L
        q = lambda x: x.reshape(S, 32, 8)
        s.score = q(m["score"]).astype(float)
        s.n = q(m["n"]).astype(float)
        s.top = s.n >= L - NEAR
        s.long = np.clip((s.n + ~s.top - (L - 4096)) / 4096, 0, 1)
        s.words = np.minimum(s.n + 1, L)

    def value(s, rule):
        """(value [steps, 32, 8], counted)"""
        al = np.ones_like(s.top)
        return {0: (s.score, al), 1: (np.where(s.top, -1.0, s.score), al), 2: (s.score, ~s.top), 3: (s.score - s.long, ~s.top)}[rule]

    def adv(s, rule):
        return norm8(*s.value(rule))

    def used(s):
        return s.adv(TRUE[kind(s.run)[0]])


if __name__ == "__main__":
    tot = {}
    for r in RUNS:
        R = Rule(r)
        S = R.S
        c = {k: curve(r, "critic/advantages/" + k, S) for k in ("mean", "max", "min")}
        o = []
        for k in range(4):
            a = R.adv(k)
            w = R.words
            o.append(
                (np.abs((a * w).sum((1, 2)) / w.sum((1, 2)) - c["mean"]) < 5e-4)
                & (np.abs(a.max((1, 2)) - c["max"]) < 0.02)
                & (np.abs(a.min((1, 2)) - c["min"]) < 0.02)
            )
        o = np.array(o).sum(1)
        t = tot.setdefault(kind(r)[0], np.zeros(5, int))
        t += np.r_[S, o]
    for k, v in tot.items():
        print(k, "steps", v[0], "| steps that fit all three curves under", dict(zip(RULES, v[1:].tolist())), "| true rule:", RULES[TRUE[k]])
