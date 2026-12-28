"""Common parts of all my programs: a group of runs as arrays, the paper's audit from sums over prompts, partitions into environments, injections. Written anew from the description in the method."""
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[_k] = "1"
import numpy as np, time, json, collections
S = "/tmp/claude-0/s/625040582971/scratchpad/"; E = S + "plan58/environments/"
PAY = "/home/user/Google---The-Gemma-4-Developer-Agent-and-paper-Competition/research/killtest/big/pay/"


def centre(v, lots, n=None):
    """minus the mean of the prompt; v: [responses] or [responses, k]"""
    n = np.bincount(lots) if n is None else n
    if v.ndim == 1: return v - (np.bincount(lots, v) / n)[lots]
    o = np.argsort(lots, kind="stable"); st = np.r_[0, np.cumsum(n)[:-1]]
    return v - (np.add.reduceat(v[o], st, 0) / n[:, None].astype(v.dtype))[lots]


def bands(long): return np.searchsorted(np.quantile(long, (.2, .4, .6, .8)), long)


class Group:
    """read, true: per response; lots: prompt 0..P-1; X: uint8 token yes/no [responses, tokens]; long: length; label: per prompt"""
    def __init__(g, read, true, lots, X, long, label, words=None, step=None):
        o = np.argsort(lots, kind="stable"); g.read, g.true, g.lots, g.long = read[o].astype(float), true[o].astype(float), lots[o], long[o].astype(float)
        g.order, g.words, g.step = o, words, None if step is None else step[o]
        g.m = np.bincount(g.lots); g.P = len(g.m); g.n = len(o); g.st = np.r_[0, np.cumsum(g.m)[:-1]]; g.label = np.asarray(label)
        g.t = centre(g.true, g.lots, g.m); g.r = centre(g.read, g.lots, g.m)
        x = X[o].astype(np.float32); g.x = x - (np.add.reduceat(x, g.st, 0) / g.m[:, None].astype(np.float32))[g.lots]; g.band = bands(g.long); g.W = x.shape[1]
        g.xx = None

    def usual(g, e): return np.array([np.mean(e[g.band == b] ** 2) for b in range(5)])[g.band]

    def error_paper(g):
        """the paper's error: reading scaled so that the error has no projection on the claim, minus the claim"""
        return g.r * (g.t @ g.t) / (g.r @ g.t) - g.t

    def sums(g, e, u=None):
        """per prompt and token: push and noise; per prompt: size"""
        u = g.usual(e) if u is None else u
        return dict(push=np.add.reduceat(g.x * e[:, None].astype(np.float32), g.st, 0).astype(np.float64), noise=np.add.reduceat(g.x ** 2 * u[:, None].astype(np.float32), g.st, 0).astype(np.float64), ubar=float(u.mean()), u=u)


def onehot(of, many):
    h = np.zeros((many, len(of))); h[of, np.arange(len(of))] = 1; return h


def z_of(s, m, of, many, floor=.02):
    """z of every (environment, token): the paper's statistic"""
    h = onehot(of, many); push, noise, size = h @ s["push"], h @ s["noise"], h @ m
    return push / np.sqrt(np.maximum(noise, 1e-9 + floor * size[:, None] * s["ubar"]))


def real_parts(label, part, dice):
    """every label's prompts dealt at random into round(n / part) environments; -> environment of every prompt, number, label of every environment"""
    of, k, who = np.zeros(len(label), int), 0, []
    for a in np.unique(label):
        j = dice.permutation(np.flatnonzero(label == a)); n = max(1, round(len(j) / part)); of[j] = k + np.arange(len(j)) % n; k += n; who += [a] * n
    return of, k, np.array(who)
