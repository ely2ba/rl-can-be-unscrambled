"""Has this machine what the exam needs: Python packages, a processor that runs the C sums, memory, disk? Called by exam.sh before anything is fetched, so that a missing package cannot pass for a run that cannot be used.
    python ready.py        exit code 1: something is lacking, nothing is fetched"""
import importlib.metadata
import os
import shutil
import sys
import types
from pathlib import Path

REHEARSED, lacking, notes = {"numpy": "2.2.6", "torch": "2.10.0", "tokenizers": "0.22.2"}, [], []
MEMORY, DISK = 2.5, 650                                                    # gigabytes free; megabytes free beside what is fetched already

if sys.version_info < (3, 11):
    lacking.append("Python 3.11 or newer")
for name, version in REHEARSED.items():
    try:
        found = importlib.metadata.version(name)
        notes.append(name + " " + found + ("" if found.split("+")[0] == version else " (ANOTHER VERSION THAN IN THE REHEARSAL, " + version + ")"))
    except importlib.metadata.PackageNotFoundError:
        lacking.append("the Python package " + name + " " + version)
if lacking:
    raise SystemExit("LACKING: " + ", ".join(lacking))
print("Python %d.%d.%d," % sys.version_info[:3], ", ".join(notes), flush=True)

from base import add, center, ctypes, guess, hold, lib, ptr                # a processor without AVX2 ends the program here or a few lines below
import numpy as np
import tokenizers
import torch
from hub import size_of
from runs import WORK


def sums():
    """every function of sums.c on small random numbers against numpy"""
    dice, N, G, V, m = np.random.default_rng(1), 48, 6, 300, 270
    t = types.SimpleNamespace(N=N, G=G, g=np.arange(N, dtype=np.int32) % G, on=dice.random(N) < .9)
    has = dice.random((V, N)) < .2
    has[:, 0] |= ~has.any(1)
    t.w, (who, t.a) = np.arange(V), np.nonzero(has)
    t.a, t.rp = t.a.astype(np.uint16), np.r_[0, np.cumsum(has.sum(1))].astype(np.int32)
    x, A = dice.normal(size=len(t.a)), dice.normal(size=(N, m))
    X = np.zeros((V, N))
    X[who, t.a] = x
    row = np.where(np.arange(V) % 7, np.arange(V), -1)
    want, one, two = np.where((row >= 0)[:, None], X @ A, 0), np.zeros((V, m), np.float32), np.zeros((V, m))
    add(one, t, row, x, A)
    add(two, t, row, x, A)
    good = [np.abs(one - want).max() < 1e-3, np.abs(two - want).max() < 1e-9]
    w, Q = dice.random(N), np.eye(G)[t.g]
    B = A - (Q.T @ (A * w[:, None]) / (Q.T @ w)[:, None])[t.g]
    v = w * t.on
    B = np.where(t.on[:, None], B - .5 * (Q.T @ (B * v[:, None]) / (Q.T @ v)[:, None])[t.g], 0)
    good.append(np.abs(center(A, t, w, w, .5) - B).max() < 1e-5)
    good.append((hold(t, np.where(np.arange(V) < 50, np.arange(V), -1), 50) == has[:50].T).all())
    P = np.ascontiguousarray(has[:50].T)
    S, win, lose, k = P.copy(), np.ascontiguousarray(t.on & (np.arange(N) % 3 == 0)), np.ascontiguousarray(t.on & (np.arange(N) % 3 > 0)), dice.random((N, 50), dtype=np.float32)
    lib.swap(N, 50, ptr(t.g), G, ptr(win), ptr(lose), ptr(k), ptr(S))
    both = np.minimum(Q.T @ (P & win[:, None]), Q.T @ (~P & lose[:, None]))
    good.append(np.array_equal(Q.T @ S, Q.T @ P) and np.array_equal(Q.T @ (P & win[:, None] & ~S), both) and np.array_equal(Q.T @ (~P & lose[:, None] & S), both))
    r, a, f, b, out, back = who.astype(np.int32), t.a.astype(np.int32), x.astype(np.float32), dice.normal(size=N), np.zeros(V), np.zeros(N)
    lib.times(ctypes.c_int64(len(f)), ptr(r), ptr(a), ptr(f), 1, ptr(b), ptr(out))
    lib.back(ctypes.c_int64(len(f)), ptr(r), ptr(a), ptr(f), 1, ptr(out), ptr(back))
    good.append(np.abs(out - X @ b).max() < 1e-4 and np.abs(back - X.T @ (X @ b)).max() < 1e-3)
    p = guess(np.array([5, 6, 7, 5, 6, 8, 5, 6, 7]), np.array([0, 3, 6, 9]), (1, 2))              # by hand: 5 is followed by 6 in both other texts, 5 6 by 7 in one and by 8 in the other
    good.append(np.abs(p - [0, .5, .375, 0, .5, 0, 0, .5, .375]).max() < 1e-6)
    return good


if not all(sums()):
    lacking.append("C sums that are right (_sums.so); parts that agree with numpy: " + " ".join(str(bool(x)) for x in sums()))
if Path(__file__).resolve().parent in (Path(WORK).resolve() / "x").parents:
    lacking.append("a folder EXAM_WORK outside of the package")
place = next(p for p in (Path(WORK).resolve() / "x").parents if p.exists())     # the folder itself or, before the first start, the nearest one above it; nothing is written here
memory = int(open("/proc/meminfo").read().split("MemAvailable:")[1].split()[0]) / 1e6
disk, there = shutil.disk_usage(place).free / 1e6, size_of(WORK)
if not os.access(place, os.W_OK):
    lacking.append("the right to write into " + str(place))
if memory < MEMORY:
    lacking.append("%.1f GB of free memory (there are %.1f)" % (MEMORY, memory))
if disk + there < DISK:
    lacking.append("%d MB of free disk in %s (there are %.0f)" % (DISK, WORK, disk))
if lacking:
    raise SystemExit("LACKING: " + ", ".join(lacking))
print("ready: %.1f GB of memory and %.0f MB of disk free, %.0f MB fetched already, in %s; the C sums are right" % (memory, disk, there, WORK))
