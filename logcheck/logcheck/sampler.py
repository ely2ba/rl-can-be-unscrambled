"""Does the log hold the probabilities from which the sampler really drew? (Section 7.2)

Some samplers leave out unlikely tokens (top-p, min-p) and still log the probability before the cut. The order
of two responses hardly suffers from that, the limit for a single response does (`OnePass.used`).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass
class Cut:
    """expected: how often another token should have been drawn where one token had at least the probability `top`.
    found: tokens with a probability of at most 1 - top that were drawn anywhere, so at least as many as there should be.
    smallest: the smallest probability that was ever drawn, among so many tokens"""
    top: float
    expected: float
    found: int
    smallest: float
    tokens: int

    @property
    def hidden(self) -> bool:
        """far fewer rare draws than the logged numbers predict"""
        return self.expected >= 20 and self.found < self.expected - 5 * self.expected ** 0.5

    def __str__(self) -> str:
        head = (f"where one token had at least {self.top:.0%}, the log predicts {self.expected:.0f} other draws; "
                f"{self.found} such tokens are there; smallest probability drawn {self.smallest:.1e}. ")
        if self.expected < 20:
            return head + "Too few tokens to say more."
        if self.hidden:
            return head + "The sampler left out unlikely tokens, and the log does not say so."
        if self.tokens >= 100_000 and self.smallest > 1e-4:
            return head + ("Not one very unlikely token in so many: ask how the sampler was set. (In four public runs "
                           "without a cut the smallest was some 1e-8.)")
        return head + "No sign of a cut, which is no proof: where the model was unsure, a cut stays hidden."


def hidden_cut(logged: Sequence[Sequence[float]], top: float = 0.95) -> Cut:
    """logged: for every response the log-probabilities of its tokens from the sampler's log. Some hundred thousand
    tokens are enough. A sampler with top-p = 0.95 draws nothing else where one token has 95 % or more."""
    p = np.exp(np.concatenate([np.asarray(x, float) for x in logged]))
    if not (np.isfinite(p).all() and (p <= 1 + 1e-6).all()):
        raise ValueError("these are not log-probabilities")
    sure = p[p >= top]
    return Cut(top, float(((1 - sure) / sure).sum()), int((p <= 1 - top).sum()), float(p.min()), len(p))
