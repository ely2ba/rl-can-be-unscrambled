"""Common parts: one thread, the C sums, weighted least squares, the robust row weights, printing. Everything numerical that two tests share stands here once.
Every program imports this file before numpy: the number of threads is only heeded if it is set before."""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
import ctypes
import json
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
lib, P_ = ctypes.CDLL(os.environ.get("EXAM_SUMS", str(HERE / "_sums.so"))), ctypes.c_void_p      # EXAM_SUMS: sums.c compiled again, for a processor without AVX2
T0 = time.time()


def ptr(a):
    return a.ctypes.data_as(P_)


def memory():
    """gigabytes in use by this program: now, at most"""
    s = open("/proc/self/status").read()
    return tuple(int(s.split(k)[1].split()[0]) / 1e6 for k in ("VmRSS:", "VmHWM:"))


def say(*a):
    print("%6.0f s %.2f GB |" % (time.time() - T0, memory()[0]), *a, flush=True)


def write(file, **arrays):
    """an .npz in one go: never half a file, so that a stopped program can go on where it was"""
    file = Path(file)
    part = file.with_name(file.name + ".part.npz")
    np.savez_compressed(part, **arrays)
    os.replace(part, file)


def center(P, t, w1, w2, kappa):
    """P [responses, columns] minus the question's mean (weights w1), nothing for untrained responses, minus kappa x the mean over the trained with weights w2"""
    P = np.ascontiguousarray(P, np.float32)
    w1, w2, on = (np.ascontiguousarray(x, np.float32) for x in (w1, w2, t.on))
    lib.center(ptr(P), t.N, P.shape[1], ptr(t.g), t.G, ptr(w1), ptr(w2), ptr(on), ctypes.c_float(kappa))
    return P


def hold(t, column, m):
    """responses x words: does the response hold the word? column: token -> column or -1"""
    P, c = np.zeros((t.N, m), np.float32), np.ascontiguousarray(column[t.w], np.int32)
    lib.hold(len(c), ptr(t.rp), ptr(c), ptr(t.a), m, ptr(P))
    return P


def add(X, t, rid, x, A, first=0):
    """X[row, first:] += sum of x * A[response] over the entries of the step t; rid: row of every distinct token or -1"""
    rid, A = np.ascontiguousarray(rid, np.int32), np.ascontiguousarray(A, X.dtype)
    x = np.ascontiguousarray(x, X.dtype)
    if X.dtype == np.float32:
        lib.step_add(len(rid), ptr(t.rp), ptr(rid), ptr(t.a), ptr(x), t.N, ptr(A), A.shape[1], P_(X.ctypes.data + 4 * first), X.shape[1])
    else:
        lib.step_add_d(len(rid), ptr(t.rp), ptr(rid), ptr(t.a), ptr(x), ptr(A), X.shape[1], ptr(X))


def wls(X, y, w, ridge=1e-9):
    """weighted least squares; y may have several columns"""
    M = (X * w[:, None]).T @ X
    d = np.sqrt(np.maximum(np.diag(M), 1e-30))
    b = np.linalg.solve(M / d[:, None] / d + ridge * np.eye(len(d)), ((X * w[:, None]).T @ y) / (d if y.ndim == 1 else d[:, None]))
    return b / (d if y.ndim == 1 else d[:, None])


def nonneg(F, t, w):
    """parts of a variance by least squares, none of them negative: all subsets are tried"""
    n = F.shape[1]
    M, q, best = (F * w[:, None]).T @ F, F.T @ (w * t), (np.inf, None)
    for s in range(1, 2 ** n):
        j = [i for i in range(n) if s >> i & 1]
        D = np.sqrt(np.diag(M)[j]) + 1e-300
        b = np.linalg.solve(M[np.ix_(j, j)] / D[:, None] / D + 1e-9 * np.eye(len(j)), q[j] / D) / D
        if (b < 0).any():
            continue
        e = -2 * b @ q[j] + b @ M[np.ix_(j, j)] @ b
        if e < best[0]:
            o = np.zeros(n)
            o[j] = b
            best = (e, o)
    return best[1]


def robust(X, y, parts, first=None, rounds=6, cut=3.):
    """row weights: 1 / (non-negative mix of `parts` and of the fitted value squared); rows beyond 3 sigma count less. first: weights to begin with"""
    if first is None:
        s = parts.sum(1)
        m = np.median((y - np.median(y)) ** 2)
        first = 1 / (s / np.median(s) * m + m)
    w = first
    for _ in range(rounds):
        f = X @ wls(X, y, w)
        r, F = y - f, np.c_[parts, f ** 2]
        v = np.full(len(r), np.median(r ** 2) / .455)
        for _ in range(4):
            c = nonneg(F, np.minimum(r ** 2, 9 * v), 1 / v ** 2)
            v = F @ c
            v = np.maximum(v, 1e-3 * np.median(v))
        w = np.minimum(1., cut / np.maximum(np.abs(r) / np.sqrt(v), 1e-9)) / v
    return w, c, v


def wilson(k, n, z=1.96):
    """95 % interval of a share"""
    if not n:
        return 0., 1.
    p, d = k / n, 1 + z * z / n
    m, h = (p + z * z / 2 / n) / d, z * np.sqrt(p * (1 - p) / n + z * z / 4 / n / n) / d
    return float(m - h), float(m + h)


def guess(tokens, start, sizes=(1, 2, 3, 5, 8, 12, 20), mix=2., bits=27):
    """chance of every token from the texts of the step alone (sums.c): what the last 1, 2, 3 ... tokens before it (sizes) were followed by in the other responses and earlier in its own.
    The table of contexts has at most 2^bits places (1.1 GB); a step whose texts need more is done with the contexts 1 to 4"""
    tokens, start, sizes = np.ascontiguousarray(tokens, np.int32), np.ascontiguousarray(start, np.int64), np.array(sizes, np.int32)
    p = np.zeros(len(tokens), np.float32)
    bad = lib.guess(len(start) - 1, ptr(start), ptr(tokens), len(sizes), ptr(sizes), ctypes.c_float(mix), ptr(p), bits)
    if bad and len(sizes) > 4:
        say("the table of contexts would grow too large; contexts 1 to 4 instead")
        guess.shortened += 1
        return guess(tokens, start, (1, 2, 3, 4), mix, bits)
    if bad:
        raise MemoryError("no memory for the table of contexts")
    return np.minimum(p, 1.)


guess.shortened = 0                                                        # how often the shorter contexts had to do


def guessed_dose(tokens, start):
    """what stands in for 1 - p where the log holds no probabilities: (1 - guessed chance) squared. Contexts and the square were chosen on raw steps of Repair-30B, where p is known"""
    return (1 - guess(tokens, start)) ** 2


def keep(file, d):
    """a dictionary as json in lines of about 200 characters, in one go"""
    part, lines = Path(str(file) + ".part"), [""]
    for x in json.JSONEncoder(default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x)).iterencode(d):
        if len(lines[-1]) + len(x) > 200:
            lines.append("")
        lines[-1] += x
    part.write_text("\n".join(lines) + "\n")
    os.replace(part, file)
