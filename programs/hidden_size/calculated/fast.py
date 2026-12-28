"""The inner loops in C (fast.c), compiled at the first import into WORK/lib. Needs gcc and a processor with AVX-512.

Table: a sparse table responses x words. adam_rows, Replay: Adam replayed on single rows of a matrix. audit_all: the audit's
values for many readings at once."""

import ctypes, os, subprocess
import numpy as np
from library import compiled

L = compiled("fast")
P = np.ctypeslib.ndpointer
f, d, i8, i64, u16 = (P(t, flags="C") for t in (np.float32, np.float64, np.int8, np.int64, np.uint16))
I, F, D = ctypes.c_int64, ctypes.c_float, ctypes.c_double
L.audit_z.argtypes = [f, f, i64, i64, I, I, f, f, f, f]
L.audit_view.argtypes = [f, i64, i8, i64, i64, I, I, f, f]
L.sales_again.argtypes = [f, f, f, f, i64, I, I, I, f, i64, D, D, D, D, d]
L.coding_add.argtypes = [u16, u16, u16, f, I, F, ctypes.c_uint32, ctypes.c_int, F, F, ctypes.c_int, f]
for k in ("audit_z", "audit_view", "sales_again", "coding_add"):
    getattr(L, k).restype = None
fN = ctypes.c_void_p
C = ctypes.c_int
U = ctypes.c_uint32
L.coding_undo.argtypes = [u16, u16, u16, f, I, I, I, C, F, F, fN, fN]
L.coding_case.argtypes = [u16, u16, u16, f, f, f, f, F, F, I, I, I, U, C, F, F, C, f, d]
L.coding_case_plain.argtypes = L.coding_case.argtypes
L.coding_case_plain.restype = None
L.coding_carry.argtypes = [u16, u16, u16, fN, f, f, F, F, I, I, I, U, C, F, F, C, f, f, f, u16]
for k in ("coding_undo", "coding_case", "coding_carry"):
    getattr(L, k).restype = None
L.sales_shift.argtypes = [f, f, f, f, i64, I, I, I, f, f, i64, f, f, D, D, D, D, D, d]
L.sales_shift.restype = None
L.sales_shift2.argtypes = [f, f, f, f, i64, I, I, I, f, f, i64, f, f, d, D, D, D, D, D, d]
L.sales_shift2.restype = None
L.sales_shift3.argtypes = [f, f, f, f, f, f, i64, I, I, I, f, f, i64, f, f, d, D, D, D, D, D, d]
L.sales_shift3.restype = None
i32 = P(np.int32, flags="C")
L.sp_dot.argtypes = [i64, i32, f, f, I, I, d]
L.sp_tdot.argtypes = [i64, i32, f, d, I, C, d]
L.sp_block.argtypes = [i64, i32, f, f, I, I, f]
L.rows_adam.argtypes = [i64, i32, f, f, f, D, i64, I, I, I, I, I, I, fN, i64, D, D, D, d, d]
for k in ("sp_dot", "sp_tdot", "sp_block", "rows_adam"):
    getattr(L, k).restype = None


class Table:
    """answers x tokens, stored by token"""

    def __init__(s, who, word, val, answers, tokens):
        o = np.lexsort((who, word))
        s.a, s.v = who[o].astype(np.int32), val[o].astype(np.float32)
        s.p = np.r_[0, np.cumsum(np.bincount(word, minlength=tokens))].astype(np.int64)
        s.n, s.T = answers, tokens

    def dot(s, y):
        out = np.empty(s.n)
        L.sp_dot(s.p, s.a, s.v, np.ascontiguousarray(y, np.float32), s.T, s.n, out)
        return out

    def tdot(s, b, square=False):
        out = np.empty(s.T)
        L.sp_tdot(s.p, s.a, s.v, np.ascontiguousarray(b, np.float64), s.T, int(square), out)
        return out

    def gram(s, k, step=4096):
        """sum over tokens of (k v)(k v)'"""
        A = np.zeros((s.n, s.n), np.float32)
        for lo in range(0, s.T, step):
            hi = min(s.T, lo + step)
            z = np.zeros((s.n, hi - lo), np.float32)
            L.sp_block(s.p, s.a, s.v, k, lo, hi, z)
            A += z @ z.T
        return A


def adam_rows(G, m0, v0, f2, rows, T, t0, lo, cut, hi, add=None, at=None, c=1.0, b1=0.9, b2=0.999):
    """G: Table with answers = updates"""
    n = len(rows)
    s1, s2 = np.empty(n), np.empty(n)
    at = np.full(T, -1, np.int64) if at is None else at
    L.rows_adam(
        G.p,
        G.a,
        G.v,
        m0,
        v0,
        f2,
        np.ascontiguousarray(rows, np.int64),
        n,
        T,
        t0,
        lo,
        cut,
        hi,
        None if add is None else add.ctypes.data,
        at,
        c,
        b1,
        b2,
        s1,
        s2,
    )
    return s1, s2


L.coding_undo_plain.argtypes, L.coding_carry_plain.argtypes = L.coding_undo.argtypes, L.coding_carry.argtypes
L.coding_undo_plain.restype = L.coding_carry_plain.restype = None

L.sp_dot_many.argtypes = [i64, i32, f, f, I, I, I, f]
L.adam_dense.argtypes = [f, f, f, f, I, i32, I, I, I, I, I, F, f, i64, f, f, f, f]
L.adam_base.argtypes = [i64, i32, f, f, f, D, i64, I, I, I, f, f, f, f, f, f]
for k in ("sp_dot_many", "adam_dense", "adam_base"):
    getattr(L, k).restype = None


def dot_many(t, Y):
    """table @ Y for many right sides. Y: [tokens, N] -> [answers, N]"""
    out = np.empty((t.n, Y.shape[1]), np.float32)
    L.sp_dot_many(t.p, t.a, t.v, np.ascontiguousarray(Y, np.float32), t.T, t.n, Y.shape[1], out)
    return out


class Replay:
    """Adam over one window with the untouched run kept dense, so that a hidden term costs little. G: Table updates x tokens; rows: token rows that can be touched"""

    def __init__(s, G, m0, v0, f2, rows, T, t0, lo, cut, hi):
        s.T, s.R, s.f2, s.cuts = T, len(rows), f2, (lo, cut, hi)
        s.col = np.full(G.T, -1, np.int32)
        s.col[rows] = np.arange(s.R)
        s.G, s.U, s.M, s.V = (np.empty((T, s.R), np.float32) for _ in range(4))
        s.q1, s.q2 = np.empty(T, np.float32), np.empty(T, np.float32)
        L.adam_base(G.p, G.a, G.v, m0, v0, f2, np.ascontiguousarray(rows, np.int64), s.R, T, t0, s.G, s.U, s.M, s.V, s.q1, s.q2)

    def __call__(s, rows, add, at):
        a, b = np.empty(len(rows), np.float32), np.empty(len(rows), np.float32)
        L.adam_dense(s.G, s.U, s.M, s.V, s.R, s.col[rows], len(rows), s.T, *s.cuts, s.f2, add, at, s.q1, s.q2, a, b)
        return a, b


L.sp_op.argtypes = [i64, i32, f, i64, f, I, I, f]
L.sp_op.restype = None


def reading_operator(t, me, IT):
    """what every token's number does to the answers that are read: [tokens, answers read]"""
    out = np.empty((t.T, IT.shape[1]), np.float32)
    L.sp_op(t.p, t.a, t.v, np.ascontiguousarray(me, np.int64), IT, IT.shape[1], t.T, out)
    return out


L.audit_all.argtypes = [f, i64, i8, i64, i64, I, I, f, I, f, f, I, f, f, f]
L.audit_all.restype = None


def audit_all(X, order, band, start, size, E, U, fl, w):
    """E: list of error vectors; -> (loudest token per environment [m, environments], loudest environment per token [m, tokens], environments at token w [m, environments])"""
    m, many = len(E), len(size)
    oe, ot, oc = np.empty((m, many), np.float32), np.empty((m, X.shape[1]), np.float32), np.empty((m, many), np.float32)
    L.audit_all(
        X,
        order.astype(np.int64),
        band,
        start,
        size,
        many,
        X.shape[1],
        np.ascontiguousarray(np.stack(E, 1), np.float32),
        m,
        np.ascontiguousarray(U, np.float32),
        np.ascontiguousarray(fl, np.float32),
        w,
        oe,
        ot,
        oc,
    )
    return oe, ot, oc
