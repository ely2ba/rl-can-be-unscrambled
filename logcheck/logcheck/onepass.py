"""One pass of a later checkpoint over the logged responses (Section 7).

The log holds the probability with which the sampler drew every token of a response. A later
checkpoint reads the same tokens once and gives its own probabilities. Every old text becomes less
likely when a model changes, trained on or not. The lift takes that out: a token's new probability
divided by its old one is 1 on average if the checkpoint does not know the response. So we add up this
ratio minus 1 and divide by its scatter. Rewarded responses rise, the others sink. Works with LoRA, too.

    later = [lc.token_logprobs(model, p, r) for p, r in zip(prompt_ids, response_ids)]
    seen = lc.one_pass(step, prompt, later, logged)      # both: tokens that carried loss
    print(seen.by_step(reward))           # follow this number from step to step
    print(seen.fits(reward))
    print(seen.used(younger))             # was the model trained on this one response?
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from .table import centered

SHUFFLES = 1000
MOST = 100.0        # a single token counts as at most this many times more likely


def token_logprobs(model: Any, prompt: Sequence[int], response: Sequence[int],
                   temperature: float = 1.0, block: int = 1024) -> np.ndarray:
    """[tokens] log-probability of every response token, given all before it.

    model: a causal language model of `transformers`, in evaluation mode
    temperature: the one that the sampler used, if it logged probabilities after dividing by it
    """
    import torch
    with torch.inference_mode():
        device = next(model.parameters()).device
        words = torch.tensor([*prompt, *response], device=device)
        states = model.base_model(words[None], use_cache=False)[0][0, len(prompt) - 1:-1]
        head, out = model.get_output_embeddings(), []
        for a in range(0, len(states), block):                # all at once would fill the card
            logits = head(states[a:a + block]).float() / temperature
            goal = words[len(prompt) + a:len(prompt) + a + len(logits), None]
            out.append(logits.log_softmax(-1).gather(1, goal)[:, 0])
        return torch.cat(out).cpu().numpy()


@dataclass
class OnePass:
    """group:  [N] responses with the same number belong to one prompt of one step
    lift:   [N] how far training pushed the response, in units of its own scatter: about 0 if the checkpoint does
            not know it, above 0 if it was rewarded, below 0 if it scored below the average of its prompt
    gap:    [N] mean distance per token between the two probabilities, a check of the setup
    step:   [N] training step of the response
    times:  [N] natural logarithm of how many times more likely the checkpoint finds the whole response than
            the sampler did. Nothing held back
    most:   [N] the highest value that this logarithm reaches on its way through the response, token by token
    """
    group: np.ndarray
    lift: np.ndarray
    gap: np.ndarray
    step: np.ndarray
    times: np.ndarray
    most: np.ndarray

    def used(self, younger: "OnePass", false_alarms: float = 0.01) -> "Used":
        """Was the checkpoint trained on this one response? younger: one_pass of the same checkpoint over
        responses that it cannot know, because they were written after it, best as many updates away from it as
        the ones in question. Of the responses that it does not know, at most a share of `false_alarms` counts as
        "evidence", by arithmetic (Ville's inequality), and about as many an "up" and a "down" each, if the younger
        ones are like them."""
        n = len(younger.lift)
        if n * false_alarms < 1:
            raise ValueError(f"{n} younger responses are too few for a line at {false_alarms:.1%}")
        low, high = np.quantile(younger.lift, [false_alarms, 1 - false_alarms])
        return Used(self.most >= -np.log(false_alarms), self.lift < low, self.lift > high, float(low), float(high))

    def apart(self) -> np.ndarray:
        """[N] how far the responses to the prompt have moved apart (standard deviation of the lift).
        Training on a prompt with different rewards moves them apart, equal rewards do not."""
        x = centered(self.lift, self.group)
        many = np.bincount(self.group)
        return np.sqrt(np.bincount(self.group, x * x) / many)[self.group]

    def by_step(self, claimed: Sequence[float]) -> dict:
        """{step: (share of pairs in the claimed order, number of pairs)}. The number to follow from step to
        step: if the rewards of a step went to the wrong responses, it falls to about one half. In the
        correct logs of three public LoRA runs it lay between 69% and 100% at the next checkpoint."""
        claimed, out = np.asarray(claimed, float), {}
        for s in np.unique(self.step):
            right = pairs = 0
            for g in np.unique(self.group[self.step == s]):
                k = np.flatnonzero((self.group == g) & np.isfinite(claimed))
                i, j = np.nonzero(claimed[k][:, None] > claimed[k][None] + 1e-9)
                right, pairs = right + int((self.lift[k][i] > self.lift[k][j]).sum()), pairs + len(i)
            if pairs:
                out[s.item()] = (right / pairs, pairs)
        return out

    def fits(self, claimed: Sequence[float], seed: int = 0) -> "PassFit":
        """Compares the claimed rewards [N] (NaN: unknown) with the lifts, inside prompts"""
        claimed = np.asarray(claimed, float)
        if claimed.shape != self.lift.shape:
            raise ValueError(f"{len(self.lift)} responses, but {len(claimed)} claimed rewards")
        right, pairs, use = [], [], np.isfinite(claimed)
        groups = [np.flatnonzero(use & (self.group == g)) for g in np.unique(self.group)]
        for k in groups:
            i, j = np.nonzero(claimed[k][:, None] > claimed[k][None] + 1e-9)
            right.append(int((self.lift[k][i] > self.lift[k][j]).sum())), pairs.append(len(i))
        right, pairs = np.array(right), np.array(pairs)
        if not pairs.sum():
            raise ValueError("no prompt has responses with different claimed rewards")
        rng, beaten = np.random.default_rng(seed), 0
        for _ in range(SHUFFLES):
            other = 0
            for k in groups:
                y = rng.permutation(claimed[k])
                i, j = np.nonzero(y[:, None] > y[None] + 1e-9)
                other += int((self.lift[k][i] > self.lift[k][j]).sum())
            beaten += other >= right.sum()
        share = np.divide(right, pairs, np.full(len(pairs), np.nan), where=pairs > 0)
        worst = np.argsort(np.nan_to_num(share, nan=1), kind="stable")
        turned = [int(groups[w][0]) for w in worst[:5] if share[w] < 0.5]
        return PassFit(int(pairs.sum()), right.sum() / pairs.sum(), beaten / SHUFFLES, share, turned,
                       float(np.median(self.gap)))


@dataclass
class Used:
    """evidence: [N] at some token, the response so far is 1 / false_alarms times more likely than when it was written.
    No assumption but one: the log holds the probabilities from which the sampler really drew (see hidden_cut). down, up: [N] moved further than the
    younger ones do, a measured line. A response without a mark may have been trained on all the same"""
    evidence: np.ndarray
    down: np.ndarray
    up: np.ndarray
    low: float
    high: float

    def __str__(self) -> str:
        return (f"of {len(self.evidence)} responses {self.evidence.sum()} rose further than chance allows, {self.up.sum()} "
                f"moved up and {self.down.sum()} down further than the younger ones. The others: no answer.")


@dataclass
class PassFit:
    """pairs, right: pairs of responses to one prompt with different claimed rewards, and the share of
    them in which the better rewarded one has the larger lift. p_value: share of shuffled logs that do as well.
    by_prompt: the share for every prompt. turned: first response of the prompts read against the log"""
    pairs: int
    right: float
    p_value: float
    by_prompt: np.ndarray
    turned: list[int]
    gap: float

    def __str__(self) -> str:
        text = (f"{self.right:.1%} of {self.pairs} pairs are in the claimed order, reached by "
                f"{self.p_value * SHUFFLES:.0f} of {SHUFFLES} logs with shuffled rewards.")
        if self.p_value > 0.01:
            text = ("The claimed rewards do not fit what the model learned: " + text + " Log and "
                    "checkpoint do not belong together, the checkpoint comes too early (an update "
                    "arrives over some 20 steps), or it is too far away.")
        else:
            text = ("The claimed rewards do better than shuffled ones: " + text + " That is all: a log with "
                    "30% wrong entries gets the same sentence. Compare the share with steps that you trust (by_step).")
            if self.turned:
                text += (" Look at the prompts of these responses first, they are read against the "
                         f"log: {self.turned}.")
        return text + (" Far from the training, a checkpoint also shows what is rewarded in general, "
                       "not only whether this response was; take the next one if you can.")


def one_pass(step: Sequence, prompt: Sequence, later: Sequence[Sequence[float]],
             logged: Sequence[Sequence[float]], true: bool = True) -> OnePass:
    """step, prompt: [N]. later, logged: for every response the log-probabilities of the tokens that
    carried loss, from the checkpoint and from the sampler's log.
    true: False if an earlier checkpoint has to take the place of the log. The lift rests on the probabilities with
    which the tokens were really drawn; without them the plain sum of the changes orders more pairs."""
    if not len(step) == len(prompt) == len(later) == len(logged):
        raise ValueError("step, prompt, later and logged need one entry per response")
    lift, gap, times, most = np.zeros((4, len(step)))
    for i, (new, old) in enumerate(zip(later, logged)):
        new, old = np.asarray(new, float), np.asarray(old, float)
        if new.shape != old.shape:
            raise ValueError(f"response {i}: {len(new)} probabilities from the checkpoint, "
                             f"{len(old)} in the log")
        if not ((old <= 1e-6).all() and (new <= 1e-3).all()):              # refuses NaN, too
            raise ValueError(f"response {i}: these are not log-probabilities")
        if len(new):
            d = new - old
            r = np.exp(np.minimum(d, np.log(MOST))) - 1
            gap[i], times[i], most[i] = np.abs(d).mean(), d.sum(), max(d.cumsum().max(), 0)
            lift[i] = r.sum() / max(np.sqrt((r * r).sum()), 1e-12) if true else times[i]
    ids = np.stack([np.unique(np.asarray(x), return_inverse=True)[1].ravel() for x in (step, prompt)])
    return OnePass(np.unique(ids, axis=1, return_inverse=True)[1].ravel(), lift, gap, np.asarray(step), times, most)
