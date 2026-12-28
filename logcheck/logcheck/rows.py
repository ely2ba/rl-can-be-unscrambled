"""What two checkpoints say about each row of the two large matrices. Needs numpy only.

A "matrix" is anything that gives a block of rows when it is sliced: a numpy array, a memory-mapped
file, a torch tensor on any device, or RemoteRows of hub.py. Matrices are read in blocks of rows, so
memory stays small. Numpy has no bf16 numbers; arrays of type uint16 are taken for their bits.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any, Iterator

import numpy as np

BLOCK = 4096                                         # rows that are read together


@dataclass
class RowChange:
    """How far every row of the output matrix moved between two checkpoints.

    up:       [V] movement along the reading direction, or one bit from keep.py: True = up
    rounding: [V] standard error of `up` that comes from storing 16-bit numbers; None for one bit
    """
    up: np.ndarray
    rounding: np.ndarray | None = None


def as_numpy(block: Any) -> np.ndarray:
    """A block of rows as float32. Torch tensors are known by their methods, not imported."""
    if hasattr(block, "detach"):
        block = block.detach().float().cpu().numpy()
    if getattr(block, "dtype", None) == np.uint16:   # bits of bf16 = upper half of a float32
        block = (np.asarray(block).astype(np.uint32) << 16).view(np.float32)
    return np.asarray(block, np.float32)


def to_bf16(numbers: np.ndarray) -> np.ndarray:
    """float32 -> the 16 bits that a checkpoint stores: nearest number, ties to even, as in torch"""
    bits = np.ascontiguousarray(numbers, np.float32).view(np.uint32)
    return ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype(np.uint16)


def blocks(*matrices: Any) -> Iterator[tuple]:
    """(first row, block of the first matrix, block of the second, ...) from top to bottom"""
    sizes = {len(m) for m in matrices}
    if len(sizes) != 1:
        raise ValueError(f"the matrices have different numbers of rows: {sorted(sizes)}")
    for first in range(0, sizes.pop(), BLOCK):
        yield first, *(as_numpy(m[first:first + BLOCK]) for m in matrices)


def changed_rows(old: Any, new: Any) -> np.ndarray:
    """[V] bool: which rows of the input embedding differ between two checkpoints?

    Both are rounded to 16 bits first. A row without a gradient then stays exactly as it was,
    because the usual weight decay is too small to move a number to the next 16-bit value.
    """
    return np.concatenate([(to_bf16(a) != to_bf16(b)).any(1) for _, a, b in blocks(old, new)])


def reading_direction(old: Any, new: Any, uses: np.ndarray) -> np.ndarray:
    """[d] unit vector along which rows of the output matrix follow the reward (Appendix A.1).

    It is the leading eigenvector of the sum of dU_v^T dU_v over the generated tokens, with the sign
    of their mean row. No reward is used. The direction belongs to the start model, so it can be
    found once and kept for the run.

    old, new: [V, d] output matrix in two checkpoints, or the same rows of both
    uses:     [V] how often each token was generated in between. If all are zero, every row counts,
              and the sign stays open: Reading.orient settles it
    """
    uses, square, mean = np.asarray(uses, float), 0.0, 0.0
    for first, a, b in blocks(old, new):
        use = uses[first:first + BLOCK]
        rows = use > 0 if uses.any() else (a != b).any(1)
        change = b[rows] - a[rows]
        square = square + (change.T @ change).astype(float)
        mean = mean + use @ a
    if not np.any(square):
        raise ValueError("no row of a generated token differs between the two output matrices")
    u = square[np.argmax(np.diag(square))]
    for _ in range(300):                             # power iteration
        last, u = u / np.linalg.norm(u), square @ u
        if u @ last > (1 - 1e-9) * np.linalg.norm(u):
            break
    return u / np.linalg.norm(u) * (np.sign(u @ mean) or 1.0)


def row_change(old: Any, new: Any, direction: np.ndarray) -> RowChange:
    """Movement of every row of the output matrix along the reading direction, and its error.

    A number stored with spacing s changes by 0 or by s: right on average, with a mean square of s
    times the true change. So the mean square change of a row estimates the error of its projection.
    (For 32-bit checkpoints this error is too large, which costs little.)
    """
    up, rounding = [], []
    for _, a, b in blocks(old, new):
        change = b - a
        up.append(change @ np.asarray(direction, np.float32))
        rounding.append(np.sqrt(np.mean(change ** 2, axis=1)))
    return RowChange(np.concatenate(up).astype(float), np.concatenate(rounding).astype(float))


def projections(matrix: Any, direction: np.ndarray) -> np.ndarray:
    """[V] component of every row, rounded to 16 bits, along the reading direction"""
    return np.concatenate([as_numpy(to_bf16(block)).astype(float) @ direction
                           for _, block in blocks(matrix)])


def row_hashes(matrix: Any) -> np.ndarray:
    """[V] 64-bit hash of every row, rounded to 16 bits: shows later whether the row has changed"""
    rows = (row for _, block in blocks(matrix) for row in to_bf16(block))
    return np.array([int.from_bytes(hashlib.blake2b(row, digest_size=8).digest(), "little")
                     for row in rows], np.uint64)
