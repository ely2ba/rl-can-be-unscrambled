"""Was a property of the responses rewarded or penalized without a word in the log? (Section 3.4)"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse

from .system import Reading
from .table import centered, scaled

HARMLESS = 300            # words that nobody rewarded show what a coefficient gets by chance


@dataclass
class Hidden:
    """size:    unlogged reward for the property, in units of the logged reward
    error:   its standard error, wide enough for harmless words
    p_value: share of harmless words whose coefficient is as large, relative to its error
    limit:   an unlogged reward of this size would have been found in nine of ten cases: the larger
             of Equation 4 and of what the harmless words show
    overlap: correlation of the property with the logged reward inside prompts
    """
    size: float
    error: float
    p_value: float
    limit: float
    overlap: float

    def __str__(self) -> str:
        number = f"{self.size:+.3f} (standard error {self.error:.3f}) in units of the logged reward"
        if self.p_value <= 0.01:
            return (f"Responses with the property were rewarded {number} beside what the log says; "
                    f"{self.p_value:.1%} of equally common harmless words show as much. A property "
                    "that goes along with this one would look the same.")
        return (f"No unlogged reward for the property was found: {number}, and {self.p_value:.0%} "
                f"of equally common harmless words show as much. One of {self.limit:.2f} or more "
                "would have been found in nine of ten cases; a smaller one may exist.")


def hidden(reading: Reading, reward: np.ndarray, has: np.ndarray,
           divide_by_std: bool = False) -> Hidden:
    """Was a property rewarded beside the logged reward, and how strongly? (Eq. 13)

    reward: [N] logged rewards of all responses in the table (NaN = unknown)
    has:    [N] the suspected property, 0 / 1 or a number
    divide_by_std: True if the trainer divides the advantages of a prompt by their standard
            deviation; the unlogged term then enters before the division
    """
    reward, has = np.asarray(reward, float), np.asarray(has, float)
    group, read = reading.responses.group, np.isfinite(reading.value)
    a, f = (np.nan_to_num(centered(np.where(read, x, np.nan), group))[read] for x in (reward, has))
    if not np.abs(f).max(initial=0) > 1e-9:
        raise ValueError("the property cannot be tested: all or none of the responses to a prompt "
                         "have it")
    ratio, overlap = np.std(a) / np.std(f), a @ f / max(np.sqrt((a @ a) * (f @ f)), 1e-30)

    # which size of the term explains the movement of the weights best? A coarse and a fine grid
    size, step, at_zero = 0.0, ratio / 4, None
    for _ in range(2):
        sizes = size + step * np.arange(-20, 21)
        fit, noise = _explained(reading, _advantages(reward[:, None] + has[:, None] * sizes, group,
                                                     divide_by_std))
        at_zero = np.sqrt(fit[20] / noise) if at_zero is None else at_zero
        if at_zero < 3:
            raise ValueError(f"the logged reward stands out by only {at_zero:.1f} standard errors: "
                             "nothing can be measured in its units. Look at fits() first")
        best = int(np.clip(np.argmax(fit), 1, 39))
        size, step = sizes[best], step / 10
    left, top, right = fit[best - 1:best + 2]                  # parabola through three neighbours
    bend = max(2 * top - left - right, 1e-30)
    size += np.clip((right - left) / (2 * bend), -1, 1) * step * 10
    error = np.sqrt(2 * noise / bend) * step * 10

    # The nominal error is too small. What do words get that nobody rewarded, beside this log?
    spread = np.std(f) if np.isin(has[read], (0, 1)).all() else 0.5
    with_term = _advantages(reward[:, None] + size * has[:, None], group, divide_by_std)[:, 0]
    others = np.abs(_beside(reading, with_term, _harmless(reading, read, spread)))
    wide = max(1.0, np.quantile(others, 0.683))
    limit = max(5 * ratio / at_zero / np.sqrt(max(1 - overlap ** 2, 1e-9)),
                error * (np.quantile(others, 0.99) + 1.28 * wide))
    return Hidden(float(size), float(error * wide), float(np.mean(others >= abs(size / error))),
                  float(limit), float(overlap))


def _advantages(reward: np.ndarray, group: np.ndarray, divide: bool) -> np.ndarray:
    """[N, j] advantages that the trainer makes of the rewards [N, j]"""
    a = np.nan_to_num(centered(reward, group))
    if divide:
        square = a ** 2 - centered(a ** 2, group)              # mean over the prompt
        a = np.where(square > 1e-12, a / np.sqrt(np.maximum(square, 1e-12)), 0)
    return a


def _explained(reading: Reading, a: np.ndarray) -> tuple[np.ndarray, float]:
    """How much of the movement do the advantages a [N, j] explain, each with its own scale?

    Returns the explained sum of squares [j] and the noise per equation that the best one leaves.
    """
    aa = ay = yy = rows = 0.0
    for system in reading.systems:
        y, push = system.project(system.target), system.project(system.design @ a[system.members])
        aa, ay, yy, rows = aa + (push ** 2).sum(0), ay + y @ push, yy + y @ y, rows + len(y)
    explained = np.maximum(ay, 0) ** 2 / np.maximum(aa, 1e-30)
    return explained, float((yy - explained.max()) / rows)


def _beside(reading: Reading, a: np.ndarray, f: np.ndarray) -> np.ndarray:
    """[j] coefficient of each property f [N, j] beside the advantages a [N], in standard errors"""
    f = centered(f, reading.responses.group)
    aa = ay = yy = rows = af = fy = ff = 0.0
    for system in reading.systems:
        y = system.project(system.target)
        push, more = (system.project(system.design @ x[system.members]) for x in (a, f))
        aa, ay, yy, rows = aa + push @ push, ay + push @ y, yy + y @ y, rows + len(y)
        af, fy, ff = af + push @ more, fy + y @ more, ff + (more ** 2).sum(0)
    free = np.maximum(ff - af ** 2 / aa, 1e-9 * ff + 1e-30)
    return (fy - af * ay / aa) / np.sqrt(free * (yy - ay ** 2 / aa) / rows)


def _harmless(reading: Reading, read: np.ndarray, spread: float) -> np.ndarray:
    """[N, HARMLESS] does the response contain the token? For the tokens that are as common as the
    property (closest standard deviation inside prompts): common ones get more by chance."""
    holds = (reading.responses.counts > 0).astype(float)
    group = np.unique(reading.responses.group[read], return_inverse=True)[1]
    member = sparse.csr_array((np.ones(len(group)), (group, np.arange(len(group)))))
    per_prompt = sparse.csr_array(member @ holds[np.flatnonzero(read)])
    expected = scaled(per_prompt.power(2), 1 / np.bincount(group))
    square = np.asarray(per_prompt.sum(0) - expected.sum(0)).ravel() / len(group)
    tokens = np.flatnonzero(square > 1e-9)
    if len(tokens) < 20:
        raise ValueError(f"only {len(tokens)} tokens differ between responses to a prompt: "
                         "no harmless words to compare with")
    nearest = np.argsort(np.abs(np.sqrt(square[tokens]) - spread), kind="stable")[:HARMLESS]
    return holds[:, tokens[nearest]].toarray()
