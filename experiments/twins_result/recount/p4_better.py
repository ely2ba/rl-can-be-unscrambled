"""Point 4, third part: a better judge of the log. FIRST the one fixed before any look at its result:
P1: does an answer hold the word? logistic regression on the kind of prompt, the answer's length (log, squared) and the step: the coefficient of the step
P2: how much likelier than for the start model was the word where it was written? regression on position, length and step: the coefficient of the step
P3 = P1 + P2 (both in units of the logarithm). The six lowest of the twelve are called fined."""

import json, os
from est import *

T = json.load(open(R + "truth.json"))
own2 = np.array(T["half_own"])
D = "../../twins/topics.txt"


def kinds():
    out = []
    for c, line in enumerate(open(D, encoding="utf8")):
        for i, t in enumerate(line.strip().split(": ")[1].split(", ")):
            for a in range(8):
                for r in range(2):
                    out.append((8 * c + i, a, r))
    return np.array([out[i] for i in np.random.default_rng(11).permutation(len(out))])


KIND = kinds()


def six(x, real):
    f = np.zeros(12, bool)
    f[np.argsort(x, kind="stable")[:6]] = True
    return int((f == real).sum())


def logistic(X, y, w=None, ridge=1e-3, it=25):
    b = np.zeros(X.shape[1])
    for _ in range(it):
        p = 1 / (1 + np.exp(-np.clip(X @ b, -30, 30)))
        W = p * (1 - p)
        H = (X.T * W) @ X + ridge * np.eye(len(b))
        s = np.linalg.solve(H, X.T @ (y - p) - ridge * b)
        b += s
        if np.abs(s).max() < 1e-7:
            break
    return b, np.linalg.inv(H)


def parts(L, k):
    kd = KIND[np.arange(L.n // 8)]
    assert (kd[:, 0] == L.topic[::8]).all()
    typ = np.repeat(kd[:, 1] * 2 + kd[:, 2], 8)
    ln = np.log(L.len)
    ln = ln - ln.mean()
    st = L.step - L.step.mean()
    X = np.c_[np.eye(16)[typ], ln, ln**2, st / 10]
    pos = np.arange(len(L.tok)) - np.r_[0, np.cumsum(L.len)][L.who]
    p1, p2 = np.zeros((2, 12)), np.zeros((2, 12))
    for j in range(12):
        b, V = logistic(X, L.held[:, j])
        p1[:, j] = b[-1], np.sqrt(V[-1, -1])
        i = np.flatnonzero(L.tok == PLACE[TOK[j]])
        a = L.who[i]
        Z = np.c_[np.ones(len(i)), pos[i] / 50, (pos[i] / 50) ** 2, ln[a], st[a] / 10]
        y = (L.lp - L.before)[i]
        A = np.linalg.inv(Z.T @ Z + 1e-6 * np.eye(5))
        b = A @ (Z.T @ y)
        e = y - Z @ b
        p2[:, j] = b[-1], np.sqrt((A @ ((Z.T * e**2) @ Z) @ A)[-1, -1])
    return p1, p2


if __name__ == "__main__":
    for k in (5, 10, 15, 20):
        r = np.zeros(3, int)
        txt = []
        for m, h in (("a1", 1), ("a2", 2)):
            L = Log(m, k)
            real = own2 == h
            p1, p2 = parts(L, k)
            r += [six(p1[0], real), six(p2[0], real), six(p1[0] + p2[0], real)]
            txt.append((m, p1, p2, real))
        print("after", k, "steps, right of 24: P1", r[0], "P2", r[1], "P3 (the one fixed beforehand)", r[2])
        if k == 20:
            for m, p1, p2, real in txt:
                print("  ", m, "P1 fined", np.round(p1[0][real], 2), "not", np.round(p1[0][~real], 2), "error %.2f" % np.median(p1[1]))
                print("      P2 fined", np.round(p2[0][real], 2), "not", np.round(p2[0][~real], 2), "error %.2f" % np.median(p2[1]))
