"""The linear system behind both readers, its solution, and the reading that comes out of it."""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Callable

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import LinearOperator, cg
from scipy.special import expit, ndtr

from .table import Responses, centered

ITERATIONS = 40           # of conjugate gradients, for the sparse system of a full fine-tuning run


@dataclass
class System:
    """target = design @ advantages + error, scaled so that usual advantages and errors have size 1

    design:  [m, n] what each response would do to the weights, for an advantage of 1
    target:  [m]    what happened to the weights
    members: [n]    place of each column's response in the table
    effect:  turns token counts [N, V] into a design [m, n]; the design itself is effect(counts)
    common:  [m, k] orthonormal columns for movements that all rows share; they are projected out
    """
    design: sparse.csr_array | np.ndarray
    target: np.ndarray
    members: np.ndarray
    effect: Callable[[sparse.csr_array], sparse.csr_array | np.ndarray]
    common: np.ndarray = field(default_factory=lambda: np.zeros((1, 0)))

    def project(self, x: np.ndarray) -> np.ndarray:
        """x [m] or [m, j] without its part along the common columns"""
        return x - self.common @ (self.common.T @ x) if self.common.shape[1] else x

    def information(self) -> np.ndarray:
        """[n] squared length of every column: how strongly a response shows beside the error"""
        square = self.design.power(2) if sparse.issparse(self.design) else self.design ** 2
        return np.asarray(square.sum(0)).ravel()

    def solve(self, target: np.ndarray) -> np.ndarray:
        """Ridge solution: the minimum of |target - design @ x|^2 + |x|^2 (Eq. 10).

        target [m] or, for a dense design, [m, j]
        """
        back = self.design.T
        right = back @ self.project(target)
        if not sparse.issparse(self.design):
            normal = back @ self.project(self.design)
            return np.linalg.solve(normal + np.eye(len(normal)), right)
        shape, scale = (len(right),) * 2, 1 / (self.information() + 1)
        normal = LinearOperator(
            shape, matvec=lambda x: back @ self.project(self.design @ x) + x, dtype=float)
        scaling = LinearOperator(shape, matvec=lambda x: scale * x, dtype=float)
        return cg(normal, right, maxiter=ITERATIONS, atol=0, M=scaling)[0]


@dataclass
class Reading:
    """The advantage of every response as the weights tell it, in units of a usual advantage.

    value: [N] larger means rewarded more. Only differences between responses to one prompt mean
           something. NaN if a response cannot be read: outside of the interval, or without loss
    error: [N] standard error of the value, from 0 (known) to 1 (nothing is known)
    sign:  with LoRA the weights leave one sign open, the same for the whole reading. It is taken
           from the texts, and this is by how many standard errors. None: nothing was open
    """
    responses: Responses
    value: np.ndarray
    error: np.ndarray
    systems: list[System]
    direction: np.ndarray | None = None
    sign: float | None = None

    @classmethod
    def of(cls, responses: Responses, systems: list[System], wanted: np.ndarray) -> "Reading":
        """Solves the systems and reports the responses `wanted` [N] bool."""
        value, error = np.full((2, len(responses)), np.nan)
        for system in systems:
            value[system.members] = system.solve(system.target)
            error[system.members] = 1 / np.sqrt(1 + system.information())
        value[~wanted], error[~wanted] = np.nan, np.nan
        return cls(responses, value, error, systems)

    @property
    def word(self) -> np.ndarray:
        """[N] how reliable each value is: "good", "fair" or "poor" if more than half, more than a
        quarter, or less of the variation between responses is resolved; "none" without a value"""
        known = [self.error ** 2 < 0.5, self.error ** 2 < 0.75, self.error <= 1]
        return np.select(known, ["good", "fair", "poor"], "none")

    def probability(self, i: np.ndarray, j: np.ndarray, graded: bool = True) -> np.ndarray:
        """That response i was rewarded more than response j, given that their rewards differ.

        graded: rewards of any size. False: one of the two is a success and the other a failure,
                which is easier to tell (advantages of +1 and -1 with normal errors)
        """
        difference = self.value[i] - self.value[j]
        variance = self.error[i] ** 2 + self.error[j] ** 2
        return ndtr(difference / np.sqrt(variance)) if graded else expit(4 * difference / variance)

    def orient(self, claimed: np.ndarray, where: np.ndarray) -> "Reading":
        """Settles the open sign with the claimed rewards [N] of the responses `where` [N] bool.

        Use a step that is not under test. The audit of the others then owes the log a single bit.
        """
        use = where & np.isfinite(self.value)
        group = self.responses.group[use]
        fit = centered(self.value[use], group) @ centered(np.asarray(claimed)[use], group)
        if not abs(fit) > 0:
            raise ValueError("these responses cannot settle the sign: none of their prompts has "
                             "different rewards")
        return replace(self if fit > 0 else self.flipped(), sign=None)

    def flipped(self) -> "Reading":
        """The same reading with the opposite sign"""
        return replace(self, value=-self.value,
                       systems=[replace(s, target=-s.target) for s in self.systems],
                       direction=None if self.direction is None else -self.direction)

    def __add__(self, other: "Reading") -> "Reading":
        """Readings of two intervals of the same table, to be audited together"""
        if self.responses is not other.responses:
            raise ValueError("only readings of the same table of responses can be added")
        mine = np.isfinite(self.value)
        return replace(self, value=np.where(mine, self.value, other.value),
                       error=np.where(mine, self.error, other.error),
                       systems=self.systems + other.systems)

    def __str__(self) -> str:
        count = {w: int((self.word == w).sum()) for w in ("good", "fair", "poor")}
        text = (f"{sum(count.values())} of {len(self.value)} responses read; reliability "
                + ", ".join(f"{w}: {n}" for w, n in count.items()) + ".")
        if self.sign is not None and self.sign < 3:
            text += (f" The common sign is still open (the texts settle it by {self.sign:.1f} "
                     "standard errors only): use .orient() with a step that is not under test.")
        return text
