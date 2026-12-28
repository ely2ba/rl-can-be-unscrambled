"""The audits of Section 3.4: does a training log fit the weights?

fits     do the claimed rewards fit the reading?
hidden   was a property rewarded or penalized without a word in the log?    (unlogged.py)
mask     which parts of the text carried loss?
trained  which responses were trained on?     (from the input embedding, seen.py)
missing  is a text missing in the log?        (from the input embedding, seen.py)

Every function returns a small object. Printed, it says what was found and what that does not prove.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

import numpy as np
from scipy import sparse

from .seen import Missing, TokensInView, Trained, missing, trained
from .system import Reading
from .table import centered
from .unlogged import Hidden, hidden

__all__ = ["fits", "hidden", "mask", "trained", "missing", "TokensInView", "Fit", "Hidden", "Mask",
           "Trained", "Missing"]

SHUFFLES = 1000           # logs with shuffled rewards, to compare with


@dataclass
class Fit:
    """correlation: between claimed reward and reading, inside prompts
    p_value:  share of logs with shuffled rewards that fit as well
    pairs:    number of pairs of responses to one prompt whose claimed rewards differ
    right:    share of them in which the higher claimed reward has the higher reading
    expected: what a correct log would give, forecast from the errors of the reading
    doubt:    [N] probability that the claimed order of a response and another one to its prompt is
              wrong, mean over all pairs that it belongs to
    """
    correlation: float
    p_value: float
    pairs: int
    right: float
    expected: float
    doubt: np.ndarray

    @property
    def agreement(self) -> float:
        """How much of the expected order is there? 1 for a correct log, 0 for a foreign one"""
        return (self.right - 0.5) / max(self.expected - 0.5, 1e-9)

    def worst(self, count: int = 5) -> np.ndarray:
        """The responses whose claimed reward fits worst"""
        return np.argsort(-np.nan_to_num(self.doubt, nan=-1.0), kind="stable")[:count]

    def __str__(self) -> str:
        numbers = (f"{self.right:.1%} of {self.pairs} pairs are in the claimed order, a correct "
                   f"log would give about {self.expected:.1%}; correlation {self.correlation:+.2f} "
                   f"inside prompts, reached by {self.p_value * SHUFFLES:.0f} of {SHUFFLES} logs "
                   "with shuffled rewards")
        # A foreign log can beat all shuffled ones: successful texts share words that drift alike.
        if self.p_value > 0.01 or self.agreement < 0.4:
            turned = " Or its sign is wrong, see Reading.orient." if self.right < 0.3 else ""
            return (f"The claimed rewards do not fit the weights: {numbers}. Log and checkpoints "
                    "do not belong together, or the reading is too weak to tell." + turned)
        if self.agreement < 0.75:
            return (f"The claimed rewards fit the weights only in part: {numbers}. Many entries "
                    "are wrong, or the trained reward follows another rule than the logged one.")
        return (f"The claimed rewards belong to these weights: {numbers}. Single entries may "
                f"still be wrong, first to look at: responses {self.worst()}. A reward that all "
                "responses to a prompt share leaves no trace.")


def fits(reading: Reading, claimed: np.ndarray, seed: int = 0) -> Fit:
    """Compares the claimed rewards [N] (NaN = unknown) with the reading, always inside prompts."""
    claimed = np.asarray(claimed, float)
    if claimed.shape != reading.value.shape:
        raise ValueError(f"{len(reading.value)} responses, but {len(claimed)} claimed rewards")
    use = np.flatnonzero(np.isfinite(reading.value) & np.isfinite(claimed))
    group = np.unique(reading.responses.group[use], return_inverse=True)[1]
    x, y = centered(reading.value[use], group), centered(claimed[use], group)
    size = np.sqrt((x @ x) * (y @ y))
    if not size > 0:
        raise ValueError("no prompt has responses with different claimed rewards: "
                         "nothing to compare")
    p_value = np.mean([x @ other >= x @ y for other in _shuffled(y, group, SHUFFLES, seed)])

    better, worse = [], []
    ends = np.cumsum(np.bincount(group))[:-1]
    for members in np.split(use[np.argsort(group, kind="stable")], ends):
        i, j = np.nonzero(claimed[members][:, None] > claimed[members][None] + 1e-9)
        better.append(members[i]), worse.append(members[j])
    better, worse = np.concatenate(better), np.concatenate(worse)
    graded = len(np.unique(claimed[use])) > 2
    order = reading.probability(better, worse, graded)         # that the claimed order is right
    doubt, both = np.full(len(claimed), np.nan), np.concatenate([better, worse])
    count = np.bincount(both, minlength=len(claimed))
    wrong = np.bincount(both, np.tile(1 - order, 2), len(claimed))
    doubt[count > 0] = wrong[count > 0] / count[count > 0]
    return Fit(float(x @ y / size), float(p_value), len(order), float(np.mean(order > 0.5)),
               float(np.mean(np.maximum(order, 1 - order))), doubt)


def _shuffled(values: np.ndarray, group: np.ndarray, times: int, seed: int) -> Iterator[np.ndarray]:
    """The values [n] in a random order inside each group, `times` times"""
    rng, order = np.random.default_rng(seed), np.argsort(group, kind="stable")
    for _ in range(times):
        shuffled = np.empty(len(values))
        shuffled[order] = values[np.lexsort((rng.random(len(group)), group))]
        yield shuffled


@dataclass
class Mask:
    """strength: {part: how strongly its tokens were trained}, 1 for the part `unit`, 0 = masked
    error:    {part: standard error}, from rewards shuffled inside prompts
    """
    strength: dict[str, float]
    error: dict[str, float]
    unit: str

    def __str__(self) -> str:
        words = []
        for part, x in self.strength.items():
            e = self.error[part]
            word = ("carried loss" if x > max(0.5, 3 * e) else
                    "masked" if x + 2 * e < 0.5 else "unclear")
            words.append(f"{part} {round(x, 3) + 0.0:.3f} +- {e:.3f} ({word})")
        return (f"How strongly each part of the text was trained ({self.unit} = 1): "
                + ", ".join(words) + ". A wrong mask on a few tokens of a part would not show.")


def mask(reading: Reading, parts: dict[str, sparse.csr_array], reward: np.ndarray, unit: str,
         seed: int = 0) -> Mask:
    """Which parts of the text carried loss?

    parts:  {name: [N, V] sparse} token counts of every part, weighted with 1 - p where p is known
            and with 1 where it is not (Responses.from_tokens(...).counts makes them)
    reward: [N] claimed reward or advantage of all responses in the table
    unit:   name of a part that surely carried loss
    """
    names, group = list(parts), reading.responses.group
    if unit not in parts:
        raise ValueError(f"unit must be one of the parts {names}")
    a = np.nan_to_num(centered(reward, group))
    logs = np.column_stack([a, *_shuffled(a, group, 200, seed)])      # the true log comes first
    k = len(names)
    cross, right = np.zeros((k, k, logs.shape[1])), np.zeros((k, logs.shape[1]))
    square = np.zeros((k, logs.shape[1]))
    for system in reading.systems:
        y = system.project(system.target)
        push = [system.project(system.effect(parts[n]) @ logs[system.members]) for n in names]
        for p in range(k):
            right[p] += y @ push[p]
            square[p] += (push[p] ** 2).sum(0)
            for q in range(k):
                cross[q, p] += push[q][:, 0] @ push[p]         # part q as logged, p shuffled
    strength, error = np.zeros(k), np.zeros(k)
    for p in range(k):                                         # beside the effect of the others
        rest = [q for q in range(k) if q != p]
        solve = np.linalg.pinv(cross[np.ix_(rest, rest)][..., 0]) @ cross[rest, p]
        slope = (right[p] - right[rest, 0] @ solve) / (square[p] - (cross[rest, p] * solve).sum(0))
        strength[p], error[p] = slope[0], np.std(slope[1:])
    one = strength[names.index(unit)]
    return Mask({n: float(x / one) for n, x in zip(names, strength)},
                {n: float(x / abs(one)) for n, x in zip(names, error)}, unit)
