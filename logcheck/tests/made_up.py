"""Made-up training runs whose truth is known. No language model is involved.

An "output matrix" and an "input embedding" of random numbers (or the factors B of two "late
matrices") are trained with Adam on made-up responses and saved with 16 bits per number. At every
position of a response the distribution over the tokens is known, so the gradients are exact.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
from scipy import sparse

from logcheck import Responses
from logcheck.rows import to_bf16

VOCAB, WIDTH, PROMPTS, EACH, UPDATES = 2000, 16, 3, 8, 2


class Adam:
    """The optimizer of the made-up trainer"""

    def __init__(self, weights: np.ndarray, rate: float = 1e-4):
        self.weights, self.rate, self.m, self.v, self.t = weights.copy(), rate, 0.0, 0.0, 0

    def update(self, gradient: np.ndarray) -> None:
        self.t += 1
        self.m, self.v = 0.9 * self.m + 0.1 * gradient, 0.999 * self.v + 0.001 * gradient ** 2
        m, v = self.m / (1 - 0.9 ** self.t), self.v / (1 - 0.999 ** self.t)
        self.weights += self.rate * m / (np.sqrt(v) + 1e-12)


def write(rng: np.random.Generator, step: int) -> SimpleNamespace:
    """The responses of one step. At every position a token is planned and written with probability
    `sure`; otherwise a token of the `common` distribution is written."""
    n = PROMPTS * EACH
    prompt, length = np.repeat(np.arange(PROMPTS), EACH), rng.integers(40, 160, n)
    who = np.repeat(np.arange(n), length)
    common = 1 / np.arange(4, VOCAB + 4)
    common /= common.sum()
    planned = rng.integers(0, 100, len(who)) * 7 + 500 * prompt[who]        # words of the topic
    planned = np.where(rng.random(len(who)) < 0.1, rng.integers(0, VOCAB, len(who)), planned)
    sure = rng.random(len(who)) ** 0.5
    wrote = np.where(rng.random(len(who)) < sure, planned,
                     rng.choice(VOCAB, len(who), p=common))
    probability = sure * (wrote == planned) + (1 - sure) * common[wrote]
    place = np.arange(len(who)) - np.repeat(np.cumsum(length) - length, length)
    return SimpleNamespace(
        n=n, step=step, who=who, prompt=prompt, length=length, common=common, planned=planned,
        sure=sure, wrote=wrote, logp=np.log(probability), reasoning=place < length[who] // 2,
        question=rng.integers(0, VOCAB, (PROMPTS, 12)))


def gradient(s: SimpleNamespace, strength: np.ndarray, inner: np.ndarray) -> np.ndarray:
    """[VOCAB, d] sum over positions of strength x (written token - distribution) inner^T"""
    vote = strength[:, None] * inner

    def on_rows(token: np.ndarray, x: np.ndarray) -> np.ndarray:
        shape = (VOCAB, len(token))
        return sparse.csr_array((np.ones(len(token)), (token, np.arange(len(token)))), shape) @ x

    return (on_rows(s.wrote, vote) - on_rows(s.planned, s.sure[:, None] * vote)
            - np.outer(s.common, ((1 - s.sure)[:, None] * vote).sum(0)))


def train(steps: int, seed: int = 0, lora: bool = False, unlogged: float = 0.0,
          masked: bool = False, skipped: list | tuple = (),
          divide: bool = False) -> SimpleNamespace:
    """A run and its log. The log says: reward 0 or 1, minus the mean of the prompt, all trained.

    unlogged: reward that responses with a certain property get beside the logged one
    masked:   the first half of every response (its "reasoning") carried no loss
    skipped:  numbers of responses that were not trained on
    divide:   the trainer divides the advantages of a prompt by their standard deviation
    Checkpoints are saved every three steps, adapters after every step.
    """
    rng = np.random.default_rng(seed)
    state, inputs = rng.normal(size=WIDTH), rng.normal(size=(2, 4))
    favoured = np.linspace(0.02, 0, VOCAB)[:, None] * state    # frequent tokens fit the state
    output = Adam(rng.normal(size=(VOCAB, WIDTH)) * 0.02 + favoured)
    embedding = Adam(rng.normal(size=(VOCAB, WIDTH)) * 0.02)
    fixed = rng.normal(size=(VOCAB, 256)).astype(np.float32)
    factors = [Adam(rng.normal(size=(256, 4)) * 1e-3) for _ in range(2)]
    run = SimpleNamespace(saved={}, factors={}, fixed=fixed, steps=[], reward=[], has=[], texts=[])

    def save(step: int) -> None:
        run.saved[step] = tuple(to_bf16(x.weights) for x in (embedding, output))
        run.factors[step] = to_bf16(np.stack([x.weights for x in factors]))

    save(0)
    for step in range(1, steps + 1):
        s = write(rng, step)
        reward, has = (rng.random(s.n) < 0.5).astype(float), rng.random(s.n) < 0.4
        given = reward + unlogged * has
        advantage = given - np.bincount(s.prompt, given)[s.prompt] / EACH
        if divide:
            square = np.bincount(s.prompt, advantage ** 2)[s.prompt] / EACH
            advantage /= np.sqrt(np.where(square > 0, square, 1))
        advantage[np.isin(np.arange(s.n) + (step - 1) * s.n, skipped)] = 0
        strength = (advantage / s.length)[s.who] * (~s.reasoning if masked else 1)
        if lora:
            for k, factor in enumerate(factors):
                inner = inputs[k] + 0.7 * rng.normal(size=(len(s.who), 4))
                factor.update(fixed.T @ gradient(s, strength, inner))
        turn = rng.integers(0, UPDATES, s.n)[s.who]
        for u in range(0 if lora else UPDATES):
            now = strength * (turn == u)
            output.update(gradient(s, now, state + 0.5 * rng.normal(size=(len(s.who), WIDTH))))
            seen = np.zeros((VOCAB, WIDTH))          # all that stands before a trained token
            np.add.at(seen, s.wrote, now[:, None] * rng.normal(size=(len(s.who), WIDTH)))
            for i, total in enumerate(np.bincount(s.who, now)):
                np.add.at(seen, s.question[s.prompt[i]], total * rng.normal(size=(12, WIDTH)))
            embedding.update(seen)
        run.steps.append(s), run.reward.append(reward), run.has.append(has)
        run.texts += [np.r_[s.question[s.prompt[i]], s.wrote[s.who == i]] for i in range(s.n)]
        if lora or step % 3 == 0:
            save(step)
    run.reward, run.has = np.concatenate(run.reward), np.concatenate(run.has).astype(float)
    run.log = table(run.steps)
    return run


def table(steps: list[SimpleNamespace], part: str = "all") -> Responses:
    """What the log says about these steps; part: "all" tokens, the "reasoning" or the "answer" """
    parts = []
    for s in steps:
        use = {"all": s.wrote >= 0, "reasoning": s.reasoning, "answer": ~s.reasoning}[part]
        tokens = [s.wrote[use & (s.who == i)] for i in range(s.n)]
        logprobs = [s.logp[use & (s.who == i)] for i in range(s.n)]
        parts.append(Responses.from_tokens([s.step] * s.n, s.prompt, tokens, logprobs, VOCAB))
    return Responses.join(parts)
