"""The training log as arrays: the input of both readers and of all audits."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy import sparse


@dataclass
class Responses:
    """A training log in the form that the readers need, one row per response.

    step:   [N] training step in which the response was used. "Checkpoint s" is the one saved after
            step s, so the steps a + 1 ... b lie between checkpoint a and checkpoint b
    prompt: [N] id of the prompt, a number or a text
    counts: [N, V] sparse. How often response i generated token v under the loss mask, every time
            weighted with 1 - p (c_iv in Equation 2)
    length: [N] number of tokens that carried loss
    group:  [N] made from step and prompt: responses with the same number are compared
    """
    step: np.ndarray
    prompt: np.ndarray
    counts: sparse.csr_array
    length: np.ndarray

    def __post_init__(self) -> None:
        self.step, self.prompt = np.asarray(self.step), np.asarray(self.prompt)
        self.length = np.asarray(self.length, float)
        self.counts = sparse.csr_array(self.counts)
        rows = {"step": len(self.step), "prompt": len(self.prompt), "length": len(self.length),
                "counts": self.counts.shape[0]}
        if len(set(rows.values())) != 1:
            raise ValueError(f"every response needs one entry in each column, but got {rows}")
        prompt = np.unique(self.prompt, return_inverse=True)[1]
        pairs = np.stack([self.step, prompt])
        self.group = np.unique(pairs, axis=1, return_inverse=True)[1].ravel()

    def __len__(self) -> int:
        return len(self.step)

    @classmethod
    def from_tokens(cls, step: Sequence, prompt: Sequence, tokens: Sequence[Sequence[int]],
                    logprobs: Sequence[Sequence[float]] | None, vocab: int) -> "Responses":
        """The table from token ids.

        tokens:   for every response the ids of the tokens that carried loss, or an empty list
        logprobs: for every response the natural log-probability with which each of these tokens
                  was sampled. None if they were not kept; then every token counts fully, and the
                  reading is much worse (78 instead of 95 % of pairs in a 30B run)
        vocab:    number of rows of the output matrix
        """
        if logprobs is not None and len(logprobs) != len(tokens):
            raise ValueError(f"{len(tokens)} responses, but log-probabilities for {len(logprobs)}")
        rows = [count_tokens(ids, None if logprobs is None else logprobs[i], vocab, f"response {i}")
                for i, ids in enumerate(tokens)]
        start = np.cumsum([0] + [len(ids) for ids, _ in rows], dtype=np.int32)
        ids = np.concatenate([ids for ids, _ in rows] or [[]]).astype(np.int32)
        weight = np.concatenate([w for _, w in rows] or [[]]).astype(np.float32)
        counts = sparse.csr_array((weight, ids, start), shape=(len(rows), vocab))
        return cls(step, prompt, counts, [len(ids) for ids in tokens])

    @classmethod
    def join(cls, parts: Sequence["Responses"]) -> "Responses":
        """One table from several, for example from one part per training step."""
        step, prompt, length = (np.concatenate([getattr(p, name) for p in parts])
                                for name in ("step", "prompt", "length"))
        return cls(step, prompt, sparse.vstack([p.counts for p in parts]), length)

    def used(self) -> np.ndarray:
        """Sorted ids of all tokens that some response generated under the loss mask."""
        return np.unique(self.counts.indices)


def count_tokens(tokens: Sequence[int], logprobs: Sequence[float] | None, vocab: int,
                 name: str = "response") -> tuple[np.ndarray, np.ndarray]:
    """The distinct token ids of one response, and for each the sum of 1 - p over its places."""
    ids = np.asarray(tokens)
    if ids.size == 0:
        return np.zeros(0, int), np.zeros(0)
    if ids.ndim != 1 or not np.issubdtype(ids.dtype, np.integer):
        raise ValueError(f"{name}: tokens must be a flat list of whole numbers (token ids)")
    if ids.min() < 0 or ids.max() >= vocab:
        raise ValueError(f"{name}: token ids run from {ids.min()} to {ids.max()}, but the matrix "
                         f"has rows 0 to {vocab - 1}")
    weight = np.ones(len(ids))
    if logprobs is not None:
        logprobs = np.asarray(logprobs, float)
        if logprobs.shape != ids.shape:
            raise ValueError(f"{name}: {len(ids)} tokens, but {logprobs.size} log-probabilities")
        if np.isnan(logprobs).any() or logprobs.max() > 1e-3:
            raise ValueError(f"{name}: log-probabilities must be numbers of at most 0, not "
                             f"{logprobs.max():.3g} (were probabilities passed instead?)")
        weight = -np.expm1(np.minimum(logprobs, 0))            # 1 - p, exact also for p near one
    distinct, place = np.unique(ids, return_inverse=True)
    return distinct, np.bincount(place.ravel(), weight)


def centered(values: np.ndarray, group: np.ndarray) -> np.ndarray:
    """values [n] or [n, k] minus their mean in each group. NaN entries stay out of the means."""
    values = np.asarray(values, float)
    known = np.isfinite(values)
    shape = (group.max(initial=-1) + 1, len(group))
    member = sparse.csr_array((np.ones(len(group)), (group, np.arange(len(group)))), shape)
    mean = (member @ np.where(known, values, 0)) / np.maximum(member @ known.astype(float), 1)
    return values - mean[group]


def scaled(matrix: sparse.csr_array, factor: np.ndarray) -> sparse.csr_array:
    """The sparse matrix with row i multiplied by factor[i]"""
    data = matrix.data * np.repeat(factor, np.diff(matrix.indptr))
    return sparse.csr_array((data, matrix.indices, matrix.indptr), shape=matrix.shape)
