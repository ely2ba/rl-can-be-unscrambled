"""The second program: its own test of the two logs (nothing imported from the folder above or from the exam).
Model of one number per output dimension i (the late matrices' change read along one direction):
    y_i = beta x P_i + common pushes_i + gamma_j x H_ij + noise,    P = sum over responses of claimed pay x push,   H_j = sum over responses of (holds the word j? - mean of its question) x
    push
noise: every response's push may be off by a random share (covariance tau^2 x sum of push push') plus white noise sigma^2; the other words of the list are small random effects (size t). The
three sizes by likelihood.
A false log of word j: all (half, a quarter of) its trained successes stand as failures, so P loses  D_j = sum over them of (1 - share of the question) x push.  gamma_j / its standard error
is the answer; above 3: exposed.
Calibration: the answers of ALL words on the log as it is; and true logs X, where the word changes places with trained failures of the same question.
A push arrives through Adam (.9, .999): factor of step k, dimension i = sum over later updates s of .1 x .9^(s - k) x rate_s / size_s,i. How "size" is guessed is what the versions differ in
(function factor).
"""

import os

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import json
import time
import numpy as np
import torch

torch.set_num_threads(1)

WORK = os.environ.get("WORK", "work") + "/"
OUT, J, LINE = WORK + "second_program/", 5120, 3.0
RECORD = WORK + "tests_32b/trainer_state.json"  # checkpoint-390/trainer_state.json of the public run
T0 = time.time()


def say(*a):
    m = int(open("/proc/self/status").read().split("VmHWM:")[1].split()[0]) / 1e6
    print("%5.0f s %.2f GB |" % (time.time() - T0, m), *a, flush=True)


def bf(x):
    return (x.astype(np.uint32) << 16).view(np.float32)


class Run:
    def __init__(s, name, a=None):
        z = np.load(OUT + name + "_meta.npz")
        s.name, s.a, s.b = name, int(z["a"]) if a is None else a, int(z["b"])
        for c in ("step", "q", "ok", "pay", "n", "form", "dose"):
            setattr(s, c, z[c])
        s.R, s.per = len(s.step), {c[4:]: z[c] for c in z.files if c.startswith("per_")}
        s.inside = s.step > s.a
        g = s.step * 100 + s.q
        s.g = np.unique(g, return_inverse=True)[1]
        s.size = np.bincount(s.g)  # trained responses of the question
        held, hp = z["held"], z["hp"]
        who = np.repeat(np.arange(s.R), np.diff(hp))
        c = np.bincount(held[s.inside[who]], minlength=100278)
        c[100257:] = 0
        share = c / s.inside.sum()
        w = np.flatnonzero((share >= 0.02) & (share <= 0.8))
        s.words = np.sort(w[np.argsort(-share[w], kind="stable")[:3500]])
        col = np.full(100278, -1)
        col[s.words] = np.arange(len(s.words))
        k = col[held]
        s.H = np.zeros((s.R, len(s.words)), bool)
        s.H[who[k >= 0], k[k >= 0]] = True
        s.lot = np.sort(np.random.default_rng(5104).choice(len(s.words), min(200, len(s.words)), replace=False))  # the exam's lot
        s.ok = s.ok.astype(bool)
        u = np.arange(s.b)  # update k = u + 1
        s.rate = 5e-5 * np.where(u < 5, u / 5, 0.5 * (1 + np.cos(np.pi * (u - 5) / 395)))
        say(name, "| trained", int(s.inside.sum()), "successes", int((s.ok & s.inside).sum()), "| words", len(s.words))

    def chunks(s, m=1500):
        for lo in range(0, s.R, m):
            hi = min(s.R, lo + m)
            yield slice(lo, hi), np.fromfile(OUT + s.name + "_V.raw", np.float32, (hi - lo) * J, offset=4 * lo * J).reshape(-1, J)

    def centred(s, X, half=False):
        """columns minus the mean over the trained responses of the question; half: kept in half precision (memory), some columns at a time"""
        o, st, out = np.argsort(s.g, kind="stable"), np.r_[0, np.cumsum(s.size)[:-1]], np.zeros(X.shape, np.float16 if half else np.float32)
        for lo in range(0, X.shape[1], 300):
            x = X[:, lo : lo + 300].astype(np.float32)
            out[:, lo : lo + 300] = x - (np.add.reduceat(x[o], st, 0) / s.size[:, None]).astype(np.float32)[s.g]
        return out

    def change(s, layers):
        """5120 x 640 (or fewer), sign of the norm behind the matrix, last save minus first"""
        sign = np.sign(np.load(WORK + "start_model/norms.npz")["behind"])
        if s.name == "main":
            x = bf(np.load(OUT + "B_main390.npy"))
            first = 0.0
        else:
            d = WORK + "start_model/B %s %d.npy"
            x, first = bf(np.load(d % ("run-" + s.name[3], s.b))), bf(np.load(d % ("run-" + s.name[3], 60)))
            if layers != "48-57":
                x, first = np.concatenate([x, bf(np.load(OUT + f"B_{s.name}_{s.b}.npy"))]), np.concatenate([first, bf(np.load(OUT + "B_parent60.npy"))])
        x = x - first
        x[:20] *= sign[: len(x), :, None]
        x = x[:20] if layers == "48-57" else x[12:32]
        return (x.transpose(1, 0, 2).reshape(J, -1) * 1e4).astype(np.float64)


def gradient_norm():
    h = [x for x in json.load(open(RECORD))["log_history"] if "grad_norm" in x]
    return np.array([x["grad_norm"] for x in h])


def factor(run, size="pay", clip=None, course=None):
    """[steps, 5120]: what one unit of push / words of the step moves until the last save.
    size: 'theirs' = pushes without the pay, learning rate inside the running size, no change of rate or size while a push arrives (late.py); 'all' = the same without the learning rate inside, exact arrival;
    'pay' = pay x push; 'norm' = pay x push, but every step scaled to the published size of the gradient (main run)"""
    b, a, w, r = run.b, run.a, np.maximum(run.per["words"], 1).astype(float)[:, None], run.rate
    if size == "theirs":
        g2 = run.per["all2"] / w**2 * r[:, None] ** 2
    elif size == "all":
        g2 = run.per["all2"] / w**2
    else:
        g2 = run.per["pay2"] / w**2
    scale = np.ones(b)
    if size == "norma":  # as 'norm', but the shape over the dimensions from the pushes without pay: no reward enters the factor at all (auditor)
        g2 = run.per["all2"] / w**2
    if size in ("norm", "norma"):
        gn = gradient_norm()
        if clip:
            scale = np.minimum(1, clip / gn)
        g2 = g2 / g2.sum(1, keepdims=True) * (gn * scale)[:, None] ** 2
    v, m, V = np.zeros(J), 0.0, np.zeros((b, J))
    for k in range(b):
        v, m = 0.999 * v + g2[k], 0.999 * m + 1
        V[k] = np.sqrt(v / m)
    V = np.maximum(V, 1e-3 * np.median(V, 1, keepdims=True) + 1e-300)
    F = np.zeros((b, J))
    if size == "theirs":
        for k in range(b):
            t = k + 1
            arrive = (1 - 0.9 ** (b - t + 1)) - (1 - 0.9 ** (a - t + 1) if a >= t else 0.0)
            F[k] = r[k] / V[k] * arrive
    else:
        run_ = np.zeros(J)
        for k in range(b - 1, -1, -1):
            e = r[k] / V[k] / (1 - 0.9 ** (k + 1)) if k + 1 > a else 0.0
            run_ = 0.1 * e + 0.9 * run_
            F[k] = run_
    F = F * scale[:, None] / w
    if course is not None:
        F = F * course[:, None]
    return (F / np.sqrt((F**2).mean())).astype(np.float32)


def swap(run, seed):
    """true logs X: at every trained success with the word, the word changes places with a trained failure of the same question that lacks it, where there is one"""
    rng, out = np.random.default_rng([seed, 99]), run.H.copy()
    o = np.argsort(run.g, kind="stable")
    for idx in np.split(o, np.cumsum(run.size)[:-1]):
        good, bad = idx[run.ok[idx]], idx[~run.ok[idx]]
        if len(good) == 0 or len(bad) == 0:
            continue
        G, B = run.H[good], ~run.H[bad]  # givers; places without the word
        rg, rb = rng.random(G.shape), rng.random(B.shape)
        kg, kb = np.where(G, rg, 2).argsort(0).argsort(0), np.where(B, rb, 2).argsort(0).argsort(0)
        m = np.minimum(G.sum(0), B.sum(0))
        out[good] = G & ~(kg < m)
        out[bad] = ~B | (kb < m)
    return out


class Frame:
    """all columns of one version, turned into the main axes of the arrived pushes"""

    def __init__(s, run, F, seeds=(1,), stretches=0, extra=None, split=None):
        s.run, R, W = run, run.R, len(run.words)
        P = run.pay[:, None].astype(np.float32)
        ones = np.ones((R, 1), np.float32)
        l = np.log(np.maximum(run.n, 1))[:, None]
        alive = np.bincount(run.g, run.ok, len(run.size))[run.g][:, None] > 0
        N = [ones, run.n[:, None] / 1000.0, run.centred(l), alive]
        if stretches:
            e = np.minimum((run.step - run.a - 1).clip(0) // stretches, (run.b - run.a - 1) // stretches)
            N += [np.eye(e.max() + 1)[e][:, 1:]]
        if extra is not None:
            N += [extra]
        N = np.concatenate([np.asarray(x, np.float32) for x in N], 1)
        hit = run.H[:, run.lot] & run.ok[:, None] & run.inside[:, None]
        coin = np.random.default_rng(77).random(hit.shape)
        kinds = [("all", hit), ("half", hit & (coin < 0.5)), ("quarter", hit & (coin < 0.25))]
        if split:  # controls: false entries only after, only up to the step `split`
            kinds += [("late", hit & (run.step > split)[:, None]), ("early", hit & (run.step <= split)[:, None])]
        s.kinds, s.struck, D = [k for k, _ in kinds], [h.sum(0) for _, h in kinds], []
        for _, h in kinds:
            M = np.zeros((len(run.size), h.shape[1]), np.float32)
            np.add.at(M, run.g, h.astype(np.float32))
            D.append((h - M[run.g] / 16).astype(np.float32))  # the question's mean is taken over all 16 responses, trained or not
        kinds = None
        Hc = run.centred(run.H)
        Xs = [run.centred(swap(run, x)) for x in seeds]
        s.names, blocks = ["P", "N", "D", "H"] + [f"X{x}" for x in seeds], [P, N, np.concatenate(D, 1), Hc] + Xs
        s.at = dict(zip(s.names, np.split(np.arange(sum(b.shape[1] for b in blocks)), np.cumsum([b.shape[1] for b in blocks])[:-1])))
        C, SS = np.zeros((J, sum(b.shape[1] for b in blocks)), np.float32), np.zeros((J, J), np.float32)
        for i, v in run.chunks():
            U = v * F[run.step[i] - 1]
            SS += U.T @ U
            at = 0
            for b in blocks:
                C[:, at : at + b.shape[1]] += U.T @ np.ascontiguousarray(b[i], np.float32)
                at += b.shape[1]
        del blocks, Xs, Hc, D, U, v, N, M, hit, h, coin
        SS /= np.float32(np.trace(SS) / J)  # single precision is enough: small eigenvalues only enter a sum with the white noise
        lam, Q = torch.linalg.eigh(torch.from_numpy(SS))
        del SS
        s.lam, s.Q = np.maximum(lam.numpy()[::-1].astype(float), 0), Q.numpy()[:, ::-1].copy()
        del lam, Q
        for lo in range(0, C.shape[1], 500):  # turned in place, some columns at a time
            C[:, lo : lo + 500] = s.Q.T @ C[:, lo : lo + 500]
        s.C = C
        say("columns ready", s.C.shape)

    def block(s, name):
        return s.C[:, s.at[name]].astype(np.float64)
