"""How well do the last words foretell a word, with orders 0 to n (Witten-Bell, the place itself left out)? A module, used by standin.py."""

import numpy as np


def chain(x, first, top=4, vocab=250000, keep=False):
    """x: words of many answers in a row; first: True at every first word of an answer. -> p (float32) of every place; with keep also the contexts' numbers of every order"""
    N = len(x)
    x = x.astype(np.int64)
    at = np.arange(N)
    pos = at - np.maximum.accumulate(np.where(first, at, 0))
    c = np.bincount(x, minlength=vocab).astype(np.float64)
    p = ((c[x] - 1 + 0.5) / (N - 1 + 0.5 * vocab)).astype(np.float32)
    h = np.zeros(N, np.int64)
    out = []
    for o in range(1, top + 1):
        key = np.empty(N, np.int64)
        key[0] = -1
        key[1:] = h[:-1] * vocab + x[:-1]
        key[pos < o] = -1
        s = np.argsort(key, kind="stable")
        k = key[s]
        new = np.r_[True, k[1:] != k[:-1]]
        ctx = np.empty(N, np.int64)
        ctx[s] = np.cumsum(new) - 1  # number of the last o words
        k = ctx * vocab + x
        s = np.argsort(k, kind="stable")
        k = k[s]
        new = np.r_[True, k[1:] != k[:-1]]
        g = np.cumsum(new) - 1
        cnt = np.bincount(g)
        cw = np.empty(N, np.int32)
        cw[s] = cnt[g]
        many = np.bincount(ctx)
        kinds = np.bincount(ctx[s[new]], minlength=len(many))
        C = many[ctx] - 1.0
        K = kinds[ctx] - (cw == 1) * 1.0
        q = np.where(C > 0, ((cw - 1) + K * p) / np.maximum(C + K, 1), p)
        p = np.where(pos >= o, q, p).astype(np.float32)
        h = ctx
        if keep:
            out.append(ctx.astype(np.int32))
    return (p, out) if keep else p
