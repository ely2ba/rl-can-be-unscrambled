"""Repair-30B, second program: the direction in which the rows of the output matrix changed between two checkpoints, from the full rows
of the most written words. No score, and nothing from other checkpoints. A module."""

import os

os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np, torch

torch.set_num_threads(1)
O = os.environ.get("WORK", "work") + "/second/out/"
DM = 2048


def f32(x):
    return torch.from_numpy((np.asarray(x).astype(np.uint32) << 16).view(np.float32).copy())


def step(x):
    return torch.from_numpy(
        np.exp2(((np.asarray(x) >> 7) & 0xFF).astype(np.float32) - 134.0)
    )  # distance between neighbouring 16-bit numbers at this entry


def row_size(D, s, fine=2.0**-19):
    """usual change of a row's entries, from its finest entries alone (there the rounding hides nothing)"""
    q = (s <= fine).float()
    n = q.sum(1)
    return torch.sqrt((D**2 * q).sum(1) / n.clamp(min=1)), n


def weights(s, U, wide=2.0):
    """entries that are fine enough to follow the change (step <= wide x usual change of the row), weighted by rounding error^2 + usual
    change^2"""
    u = U[:, None].clamp(min=1e-9)
    return torch.where((s <= wide * u) | (s <= 2.0**-19), 1 / (s**2 / 12 + u**2), torch.zeros(1))


def axis(D, w, b, it=12):
    """weighted principal axis: D ~ y_row x b_column"""
    w = w.clone()
    for _ in range(it):
        y = ((w * D) @ b) / (w @ (b**2)).clamp(min=1e-20)
        n = (w * D * y[:, None]).sum(0) / (w * (y**2)[:, None]).sum(0).clamp(min=1e-20)
        n = n / n.norm() * DM**0.5
        e = float((n - b).norm() / DM**0.5)
        b = n
        if e < 1e-4:
            break
    return b, ((w * D) @ b) / (w @ (b**2)).clamp(min=1e-20)


def cos(a, b):
    return float(a @ b / a.norm() / b.norm())


def loo(D, w, b):
    """one step of the axis search in which no number helps to judge itself: numerator and denominator per column (they add up over
    stretches and blocks of rows)"""
    wb = w * b
    num = wb @ torch.zeros(1) if False else (wb * D).sum(1, keepdim=True)
    den = (wb * b).sum(1, keepdim=True)
    y = (num - wb * D) / (den - wb * b).clamp(min=1e-20)
    y = torch.where(den > 0, y, torch.zeros(1))
    return (w * D * y).sum(0), (w * y * y).sum(0)


def unit(num, den):
    b = num / den.clamp(min=1e-20)
    b = torch.where(den > 0, b, torch.zeros(1))
    return b / b.norm() * DM**0.5
