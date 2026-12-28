"""A LoRA run whose output matrix stays fixed, seen in the way in which the sealed exam (pay/exam) sees a run whose output matrix moves. The sealed programs are imported, not changed.

In the exam a row is a TOKEN: its row of the output matrix moves with the pay of the responses that wrote it. Here the output matrix does not move. What moves are the late matrices that write into the residual stream, and a row is one of
their 5,120 OUTPUT DIMENSIONS. The change of the factor B of such a matrix is about
    sum over responses of  pay x v x z'        v = sum over the response's tokens of (1 - p) x (output row of the token - mean output row of the step),   z = 32 numbers, nearly the same for all responses
so instead of "who wrote this token, how often" the equations use v, one list of 5,120 numbers for every response (read.sides of pay/read.py; the paper's appendix "LoRA: late matrices that write into the residual stream").
Four things are done to v before it enters the equations, all from texts and settings, none with a reward:
  1 step     divided by the number of words over which the trainer averages (known from the trainers' public records), times the learning rate of the step
  2 Adam     divided, dimension by dimension, by the running size of the pushes so far (root of the running mean of squares, decay .999), as the exam divides every token's row by its usual size
  3 arrival  times the part of a push that momentum .9 lets arrive before the last save (steps.Run.arrived)
  4 turned   the 5,120 dimensions are turned into the main axes of all pushes (what all responses push alike comes first). In these axes the errors of different rows do not go together, and the sealed row weights can be used as they are:
             they give little weight to the loud axes, which is what read.Quieter does with one fixed formula
The change: B of 20 matrices (o_proj and down_proj of the last ten layers, 54 to 63), last save minus first, times the sign of the norm weight behind the matrix: 5,120 rows x 640 numbers (20 matrices x 32 ranks). The nearer a layer
lies to the output, the better v fits what it is pushed by. The paper's layers 48 to 57 are read beside them.
One direction in the 640 numbers makes one column of them (function one_column): inverse covariance of the rest x loadings, as in the sealed World, but every row is read with a direction that was learned from OTHER rows. In the exam 32
numbers met 40,000 rows, and it did not matter. Here 640 numbers meet 5,120 rows: a direction learned and used on the same rows bends towards whatever log it is given, true or false.
Row weights and the weight of every ten steps (correction 1) are learned by the sealed World from the log that is tested."""
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
PAY = Path("/home/user/Google---The-Gemma-4-Developer-Agent-and-paper-Competition/research/killtest/big/pay")
sys.path.insert(0, str(PAY / "exam"))
from base import robust, say, wls                                          # before numpy: one thread
import numpy as np
from steps import Run, Step, finish
from world import World

SCRATCH = "/tmp/claude-0/s/625040582971/scratchpad/"
START, LOGS = SCRATCH + "plan16/pay_data/", SCRATCH + "plan17/rule/dl/log/"      # start model (output matrix, norms) and saves of the Coding-32B runs; their logs
J, WORDS, ORDINARY, TAIL = 5120, 100278, 100257, 30                        # output dimensions; tokens; ids below are words, above are marks; steps before a stretch whose pushes are looked at (momentum)
FOLDS, RIDGE = 10, 1.                                                      # reading direction: rows in ten parts; added to the covariance of the rest: so many times the mean variance of a column
LAYERS = {"last ten": slice(12, 32), "48 to 57": slice(0, 20)}             # places among the 32 matrices of the layers 48 to 63 (o_proj, down_proj, layer after layer)
_norms = np.load(START + "norms.npz")
LAST = _norms["last"].astype(np.float32)
SIGN = np.r_[np.sign(_norms["behind"]), np.ones((12, J))].astype(np.float32)      # layers 58 to 63: taken as positive (in the layers 48 to 57 all but 4 in 10,000 are)


def rate(s):
    """learning rate of step s (0 = first): five steps of warm-up, then a cosine over 400 steps; both laboratories used this one"""
    return 5e-5 * (s / 5 if s < 5 else .5 * (1 + np.cos(np.pi * (s - 5) / 395)))


def numbers(bits):
    return (bits.astype(np.uint32) << 16).view(np.float32)


def rows(which):
    """rows of the output matrix times the weight of the last norm. The file is opened anew every time, so that it does not fill the memory"""
    return np.load(START + "head.npy", mmap_mode="r")[which].astype(np.float32) * LAST


def push(tok, weight, who, many):
    """v of every response, [responses, 5120]"""
    seen, at = np.unique(tok, return_inverse=True)
    T, near = np.zeros((many, len(seen)), np.float32), rows(seen)
    np.add.at(T, (who, at), weight)
    return T @ near - T.sum(1, keepdims=True) * ((np.bincount(at) / len(at)).astype(np.float32) @ near)


def step(k, tok, weight, n, group, success, pay, trained, words):
    """one step for the sealed programs. weight: 1 - p of every token, 0 without loss; n: tokens of every response; pay: reward minus the question's mean, in successes; trained: did the response carry loss? words: the trainer's divisor"""
    t, N = Step(), len(n)
    who, q = np.repeat(np.arange(N), n), tok < ORDINARY
    key, at = np.unique(tok[q].astype(np.int64) * N + who[q], return_inverse=True)
    w, first = np.unique(key // N, return_index=True)
    t.k, t.w, t.rp, t.a, t.d = k, w.astype(np.int32), np.r_[first, len(key)].astype(np.int32), (key % N).astype(np.uint16), np.bincount(at, weight[q]).astype(np.float32)
    t.g, t.r, t.pay, t.on, t.L, t.words = np.unique(group, return_inverse=True)[1], success.astype(float), pay.astype(float), trained, np.where(trained, n, 0).astype(float), max(words, 1)
    finish(t)
    t.V = push(tok, weight, who, N)[t.on]
    return t


class Late(Run):
    """steps: the steps in their order, from a few dozen before the stretch on; a, b: first and last save. The stretch is everything that was trained between them"""
    updates, beta1, beta2, divide, kappa, floor, second, each, draw = 1, .9, .999, False, .5, 0., True, 16, "new"
    vocabulary = ordinary = WORDS

    def __init__(s, name, steps, a, b):
        s.name, s.a, s.last, s.table, v, m = name, a, b, {}, np.zeros(J), 0.
        S, seen, s.trained = np.zeros((J, J), np.float32), np.zeros(WORDS), 0
        for t in steps:
            V = t.V * np.float32(1e9 * rate(t.k - 1) / t.words)
            v, m = v * s.beta2 + (V.astype(float) ** 2).sum(0), m * s.beta2 + 1
            if t.k <= a - TAIL:
                continue
            t.V = V / np.maximum(np.sqrt(v / m), 1e-30).astype(np.float32)
            s.table[t.k] = t
            x = t.V * s.arrived(t, a, b)[t.on, None].astype(np.float32)
            S += x.T @ x
            if t.k > a:
                seen[t.w] += np.add.reduceat(t.on[t.a].astype(np.int64), t.rp[:-1])
                s.trained += int(t.on.sum())
        size, Q = np.linalg.eigh(S)
        s.axes, s.size = Q[:, ::-1].copy(), size[::-1]
        for t in s.table.values():
            t.V = t.V @ s.axes
        s.holders, s.words, s.share, s.at = seen, np.flatnonzero(seen > 0), seen / s.trained, np.full(WORDS, -1, np.int32)
        s.R, s.at[s.words] = len(s.words), np.arange(len(s.words))
        say(name, "| steps", a + 1, "to", b, "| responses in the log", sum(t.N for t in s.table.values() if t.k > a), "trained", s.trained, "| words of the list", len(s.list_()))

    def step(s, k):
        return s.table.get(k)

    def weights(s, last, first=None, layers="last ten"):
        """the two saves, as bf16 bits [32, 5120, 32]; first None: the fresh adapter, B = 0"""
        i = LAYERS[layers]
        x = (numbers(last[i]) - (0. if first is None else numbers(first[i]))) * SIGN[i, :, None]
        s.Y = (s.axes.T @ (x.transpose(1, 0, 2).reshape(J, -1) * 1e6)).astype(float)

    def change(s, a, b):
        return s.Y, (s.Y ** 2).mean(1)[:, None], None                      # as in steps.New: a row's error is guessed from its own size

    def pieces(s):
        """piece of ten steps, counted from the first save on; the steps before it belong to the first piece"""
        return np.clip((np.arange(s.last + 1) - s.a - 1) // 10, 0, (s.last - s.a + 9) // 10 - 1)


class Read:
    """a run whose 640 columns have been read as one"""
    def __init__(s, run, y):
        s.run, s.y = run, y

    def __getattr__(s, name):
        return getattr(s.run, name)

    def change(s, a, b):
        return s.y[:, None], s.run.change(a, b)[1], None


def one_column(run):
    """y: the 640 numbers of every row as one, in successes of the claimed pay. All that is learned comes from the log that `run` holds, and never from the row itself: axis number i belongs to part i mod 10"""
    W = LateWorld.__new__(LateWorld)
    W.run, W.a, W.b, W.known, W.course, W.n, (Y, err, _) = run, run.a, run.last, None, None, run.each, run.change(run.a, run.last)
    B, C, e2, _, _ = W.sums(False)
    X, part, w = np.c_[B[:, 2 * W.n + 2], C, B[:, 2 * W.n + 1]], np.arange(J) % FOLDS, 1 / err[:, 0]      # claimed pay, common pushes, log length
    for turn in range(2):
        YY, XY, XX = ([(a[part == i] * w[part == i, None]).T @ b[part == i] for i in range(FOLDS)] for a, b in ((Y, Y), (X, Y), (X, X)))
        y = np.zeros(J)
        for i in range(FOLDS):
            yy, xy, xx = (sum(v) - v[i] for v in (YY, XY, XX))
            e = np.sqrt(np.diag(xx))
            b = np.linalg.solve(xx / e[:, None] / e, xy / e[:, None]) / e[:, None]                       # loadings of the 640 columns
            K = (yy - b.T @ xx @ b) / w[part != i].sum()
            a = np.linalg.solve(K + RIDGE * np.trace(K) / len(K) * np.eye(len(K)), b[0])
            y[part == i] = Y[part == i] @ a / (a @ b[0])
        w = robust(X, y, np.c_[err, e2])[0] if turn == 0 else w
    return y


class LateWorld(World):
    """the sealed model of a change; only the sums run over v instead of tokens"""
    def __init__(s, run, a, b, **more):
        super().__init__(Read(run, one_column(run)), run.a, b, **more)     # the sealed test asks from step 0 on; a stretch begins at its first save

    def sums(s, pieces):
        """base columns, common pushes, expected squared pushes (alike, by claimed pay), rows that are used, claimed pay in pieces of ten steps"""
        run, n = s.run, s.n
        B, C, e2, pc = np.zeros((J, 2 * n + 3)), np.zeros((J, 3)), np.zeros((J, 2)), run.pieces()
        XP = np.zeros((J, pc[-1] + 1)) if pieces else None
        for t in run.table.values():
            T = run.arrived(t, s.a, s.b)
            if np.abs(T).max() < 1e-9 or not t.on.any():
                continue
            F, V, on, pay = T if s.course is None else T * s.course[t.k], t.V.astype(float), t.on, run.claimed(t)
            B += (V * F[on, None]).T @ s.centered(t, s.pays(t))[on]
            if pieces:
                Q = np.zeros((t.N, pc[-1] + 1))
                Q[:, pc[t.k]] = pay
                XP += (V * T[on, None]).T @ s.centered(t, Q)[on]
            C += (V * T[on, None]).T @ np.c_[np.ones(t.N), t.L / 1000, t.S > 0][on]      # pushed by all alike, by length, by the questions with a success: stands for the exam's three sinking columns
            if s.course is None:
                e2 += ((V * T[on, None]) ** 2).T @ np.c_[np.ones(on.sum()), pay[on] ** 2]
        return B, C, e2, np.ones(J), XP


def coding(chain, a, b, back=60):
    """steps of a Coding-32B run (Apollo Research). chain(k): the run whose log holds step k; step k = log k - 1 = the change from save k - 1 to save k. Reward: 4 x tests passed + format; the log gives advantage,
    probabilities and loss mask. The trainer divides by the words of the questions that it did not skip (field items of its record)"""
    for k in range(max(1, a - back + 1), b + 1):
        z = np.load(LOGS + f"{chain(k)}_{k - 1:03d}.npz")
        n, m = z["n"].astype(int), z["mask"] > 0
        yield step(k, z["tok"], np.where(m, 1 - np.exp(z["lp"].astype(float)), 0).astype(np.float32), n, z["grp"], z["flags"][:, 1] > .5, z["adv"] / 4.,
                   np.bincount(np.repeat(np.arange(len(n)), n), m, len(n)) > 0, int(n[~z["skip"]].sum()))
