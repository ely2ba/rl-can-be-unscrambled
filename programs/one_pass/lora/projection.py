"""The projection under which the trainer of the Coding-32B runs published the gradient of every response: random signs, a
Walsh-Hadamard transform over all 2^28 numbers, 2^22 places drawn without replacement (sketch_transform/transform.yaml in its files).

A module. Which calls of numpy's generator made signs and places is not written down there. The places are confirmed by the published
checksum, the signs by one published pair of a full gradient and its projection, and by the cosines that card.py finds (job "prove")."""

import hashlib

import numpy as np
from torch import Tensor

ALL, KEPT = 2**28, 2**22
PLACES = "d0bbf859cf737c28ab4ce9c286b37abebabe03e3a4374701f2e138845f03671f"


def dice(stream: int, seed: int = 0) -> np.random.Generator:
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, stream])))


def places() -> np.ndarray:
    at = dice(1).choice(ALL, size=KEPT, replace=False)
    if hashlib.sha256(at.astype("<i8").tobytes()).hexdigest() != PLACES:
        raise ValueError("this numpy draws other places than the trainer's")
    return at


def signs(n: int = ALL, piece: int = 2**24) -> np.ndarray:
    """+1 or -1 for every number of the gradient, as bytes"""
    g, out = dice(0), np.empty(n, np.int8)
    for i in range(0, n, piece):
        k = min(piece, n - i)
        out[i : i + k] = np.where(g.random(k) < 0.5, 1, -1)
    return out


def walsh(x: Tensor) -> Tensor:
    """In place, not normalised, Sylvester's order. len(x) is a power of two."""
    h = 1
    while h < len(x):
        y = x.view(-1, 2, h)
        a, b = y[:, 0] + y[:, 1], y[:, 0] - y[:, 1]
        y[:, 0], y[:, 1] = a, b
        h *= 2
    return x


def project(g: Tensor, sign: Tensor, at: Tensor, kept: int = KEPT) -> Tensor:
    """g: the flat gradient (overwritten); its length is a power of two"""
    return walsh(g.mul_(sign[: len(g)]))[at] / kept**0.5
