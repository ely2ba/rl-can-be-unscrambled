"""Audits with the input embedding: which responses were trained on, and is a text missing?

A row of the input embedding gets a gradient only if its token stood in view of something that was
trained on. Without a gradient it stays the same, bit by bit, in a 16-bit checkpoint (Section 3.3).
This takes a run in which all weights are trained and the embedding is not tied to the output
matrix.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


class TokensInView:
    """Which token stood in which text. Holds a few numbers per token, not the texts.

    Add the responses of all steps from the start of the run up to the second checkpoint: momentum
    goes on moving a row for many steps, so only tokens that are new in the interval count.
    """

    def __init__(self, vocab: int):
        self.texts = np.zeros(vocab, int)            # number of responses whose text has the token
        self.owner = np.full(vocab, -1)              # the last of them that had it in view
        self.steps = np.zeros(vocab, int)            # number of steps in which some text has it
        self.latest = np.full(vocab, -1)             # the last of these steps
        self.step: list[int] = []                    # step of every response, in the order added

    def add(self, step: int, tokens: Sequence[int], last_loss: int | None = None) -> None:
        """One response.

        tokens:    ids of the whole text: prompt, the model's own tokens, tool output
        last_loss: position of the last token with loss; only tokens before it were in view of a
                   trained token. None: the end of the text, also if it was not trained on
        """
        tokens, here = np.asarray(tokens, int), np.zeros(len(self.texts), bool)
        here[tokens[:last_loss]] = True
        self.owner[here] = len(self.step)
        here[tokens] = True
        self.texts[here] += 1
        self.steps[here & (self.latest != step)] += 1
        self.latest[here] = step
        self.step.append(step)

    def own(self, first: int, last: int) -> tuple[np.ndarray, np.ndarray]:
        """(token, response) for the tokens that one response of steps first + 1 ... last had in
        view and that stand in no other text"""
        token = np.flatnonzero((self.texts == 1) & (self.owner >= 0))
        token = token[(self.latest[token] > first) & (self.latest[token] <= last)]
        return token, self.owner[token]


@dataclass
class Trained:
    """verdict:   [N] "trained", "not trained" or "open", one per response in the order added
    own:       [N] number of tokens that this response alone had in view
    changed:   [N] number of their rows that changed
    unmoved:   share of such rows that stay the same although their response was trained on
    inside:    [N] bool, the response belongs to the interval
    denied:    responses that were trained on although the log says they were not
    untouched: responses that left no trace although the log says they were trained on
    """
    verdict: np.ndarray
    own: np.ndarray
    changed: np.ndarray
    unmoved: float
    inside: np.ndarray
    denied: np.ndarray
    untouched: np.ndarray

    def rows(self, group: np.ndarray) -> tuple[int, int]:
        """(changed rows, rows) of a group of responses [N] bool, for example of all failed ones.

        Groups show a filter far more surely than single responses do.
        """
        use = self.inside & np.asarray(group, bool)
        return int(self.changed[use].sum()), int(self.own[use].sum())

    def __str__(self) -> str:
        yes, no, unknown = (int((self.verdict[self.inside] == v).sum())
                            for v in ("trained", "not trained", "open"))
        text = (f"{yes} responses were trained on, {no} left no trace, {unknown} stay open for "
                "want of tokens of their own. ")
        if len(self.denied):
            text += (f"The log is wrong about {len(self.denied)} that it calls untrained, first "
                     f"responses {self.denied[:5]}. ")
        if len(self.untouched):
            text += (f"{len(self.untouched)} without a trace are trained ones by the log, first "
                     f"responses {self.untouched[:5]}. ")
        return text + ("A missing trace is weak evidence for a single response: small updates are "
                       "lost in 16-bit numbers (for 5 of 100 trained responses of one public run).")


def trained(changed: np.ndarray, view: TokensInView, first: int, last: int,
            claimed: np.ndarray | None = None) -> Trained:
    """Was a response of steps first + 1 ... last trained on?

    changed: [V] bool, which rows of the input embedding changed between checkpoint `first` and
             checkpoint `last` (rows.changed_rows, or keep.load_bits(...).changed)
    claimed: [N] bool, trained on or not according to the log, if that is to be compared
    """
    step, (token, owner) = np.asarray(view.step), view.own(first, last)
    own = np.bincount(owner, minlength=len(step))
    moved = np.bincount(owner, changed[token], len(step)).astype(int)
    # One changed row shows that its response was trained on. How many of the other rows of such
    # responses stayed the same? So often, at least, an unchanged row misleads.
    sure = moved > 0
    unmoved = (own - moved)[sure].sum() / max((own - 1)[sure].sum(), 1)
    verdict = np.select([sure, (own > 0) & (unmoved ** own < 0.05)], ["trained", "not trained"],
                        "open")
    inside = (step > first) & (step <= last)
    denied = untouched = np.zeros(0, int)
    if claimed is not None:
        claimed = np.asarray(claimed, bool)
        denied = np.flatnonzero(inside & ~claimed & (verdict == "trained"))
        untouched = np.flatnonzero(inside & claimed & (verdict == "not trained"))
    return Trained(verdict, own, moved, float(unmoved), inside, denied, untouched)


@dataclass
class Missing:
    """tokens:  ids of the rows that changed although no text has their token
    unseen:  number of tokens that no text has
    noticed: number of steps of the interval whose absence from the log would have shown
    steps:   number of steps of the interval that the log has
    single:  share of the trained responses whose absence would have shown, one at a time
    """
    tokens: np.ndarray
    unseen: int
    noticed: int
    steps: int
    single: float

    def __str__(self) -> str:
        rows = f"{len(self.tokens)} of {self.unseen} rows changed although no text has their token"
        if len(self.tokens) > 0.5 * self.unseen:
            return (f"{rows}. That is no missing text: the embedding is tied to the output matrix, "
                    "or one of the checkpoints is the wrong one.")
        power = (f"If one of the steps were missing, this would have shown in {self.noticed} of "
                 f"{self.steps} cases; a single missing response in {self.single:.0%}.")
        if len(self.tokens):
            return (f"{rows}: the log lacks something that was trained on. First tokens: "
                    f"{self.tokens[:8]}. {power}")
        return (f"{rows}: no sign of a missing text. {power} A text whose tokens all stand "
                "elsewhere in the log is never noticed.")


def missing(changed: np.ndarray, view: TokensInView, first: int, last: int) -> Missing:
    """Did rows of the input embedding change although no text in the log has their token?

    changed: [V] bool, as in trained(). The view has to know the texts of all steps up to `last`.
    Rows that an earlier gap has set in motion go on moving; judge them by the first interval.
    """
    unseen, alone = view.texts == 0, changed & (view.steps == 1)
    steps = {s for s in view.step if first < s <= last}
    found = trained(changed, view, first, last)
    yes, no = ((found.verdict[found.inside] == v).sum() for v in ("trained", "not trained"))
    return Missing(np.flatnonzero(changed & unseen), int(unseen.sum()),
                   len(steps & set(view.latest[alone].tolist())), len(steps),
                   float(yes / max(found.inside.sum() - no, 1)))
