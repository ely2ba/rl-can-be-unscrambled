"""Common parts, written anew: reads a log, pushes of any mark of the answers on the rows of the output matrix"""

import numpy as np, json

R = "runs/"
WORDS = json.load(open(R + "words.json"))["words"]
TOK = np.array([w["token"] for w in WORDS])
NAME = [w["text"].strip() for w in WORDS]
USED = np.load(R + "rows.npz")["used"]  # tokens whose rows came home
PLACE = np.full(151936, -1)
PLACE[USED] = np.arange(len(USED))


class Log:
    """all steps of one log in long arrays: token -> answer -> step"""

    def __init__(s, name, steps=20):
        t, lp, who, step, suc, held, top, bef, ln = [], [], [], [], [], [], [], [], []
        n = 0
        for k in range(steps):
            z = np.load(R + "%s_%03d.npz" % (name, k + 1), allow_pickle=False)
            l = np.diff(z["start"])
            m = len(l)
            t.append(PLACE[z["tokens"]])
            lp.append(z["lp"])
            who.append(np.repeat(np.arange(m), l) + n)
            step.append(np.full(m, k))
            suc.append(z["success"])
            held.append(z["held"])
            top.append(z["topic"])
            ln.append(l)
            if "before" in z.files:
                bef.append(z["before"])
            n += m
        s.tok, s.lp, s.who, s.step = np.concatenate(t), np.concatenate(lp).astype(float), np.concatenate(who), np.concatenate(step)
        s.success, s.held, s.topic, s.len = (
            np.concatenate(suc).astype(float),
            np.concatenate(held).astype(float),
            np.concatenate(top).astype(int),
            np.concatenate(ln),
        )
        s.before = np.concatenate(bef).astype(float) if bef else None
        s.n, s.K = n, steps
        s.group = np.arange(n) // 8  # eight answers of a prompt stand together
        s.used = 1 - np.exp(s.lp)  # what is left of a token's own push
        s.key = s.tok.astype(np.int64) * steps + s.step[s.who]
        s.V = len(USED)

    def centre(s, x):
        """mark minus the mean of the prompt's eight"""
        x = np.asarray(x, float)
        return x - x.reshape(-1, 8, *x.shape[1:]).mean(1).repeat(8, 0)

    def push(s, a):
        """a: a centred mark of every answer -> rows x steps: sum over the written tokens of mark x (1 - p), over the number of answers of a step"""
        return np.bincount(s.key, a[s.who] * s.used, s.V * s.K).reshape(s.V, s.K) / (s.n / s.K)

    def power(s):
        """rows x steps: sum over answers of (sum of 1 - p)^2: the size of a push if the marks had random signs"""
        k = s.tok.astype(np.int64) * s.n + s.who
        u, inv = np.unique(k, return_inverse=True)
        c = np.bincount(inv, s.used)
        return np.bincount((u // s.n) * s.K + s.step[u % s.n], c * c, s.V * s.K).reshape(s.V, s.K) / (s.n / s.K) ** 2

    def count(s):
        return np.bincount(s.tok, minlength=s.V)


def rows(name, k=20):
    z = np.load(R + "rows.npz", allow_pickle=False)
    return z["B_%s_%03d" % (name, k)].astype(float)
