"""The reader for LoRA runs: the reward of single responses from late matrices (Appendix A.2).

With LoRA the output matrix stays fixed, but late matrices write into the sum from which the next
token is predicted. To make a token more likely, an update moves this sum towards the output row of
the token. So the text says into which direction each response pushes, and the change of the
adapter's factor B says how strongly it was pushed.
"""
from __future__ import annotations

from typing import Any, Callable, Mapping

import numpy as np
from scipy import sparse

from .rows import as_numpy
from .system import Reading, System
from .table import Responses, centered

NOISE = 0.1               # (error of one output / push of a usual response) squared
COMMON = 400              # number of directions that are damped because many responses push there


def read_lora(responses: Responses, output_rows: Any, factors: Mapping[int, Any] | None = None,
              signs: Mapping[int, np.ndarray] | None = None, direction: np.ndarray | None = None,
              beta1: float = 0.9) -> Reading:
    """The advantage of every response in steps after which the adapter was saved (Eq. 3).

    responses:   the responses of the steps to be read
    output_rows: [k, d] rows of the start model's output matrix for the tokens responses.used(), in
                 this order, times the weight of the final normalization layer
    factors:     {s: [K, d, r]} factor B of K late matrices that write into the residual stream, in
                 the checkpoint after step s. Reading step s takes those after s, s - 1 and s - 2
    signs:       {s: [d]} instead of factors: one bit per output, from keep.load_signs
    direction:   [K, r] direction of an earlier reading. None: the one where responses differ most
    beta1:       momentum of Adam
    """
    used, rows = responses.used(), as_numpy(output_rows)
    if len(rows) != len(used):
        raise ValueError(f"output_rows has {len(rows)} rows, but the responses use {len(used)} "
                         "tokens: pass matrix[responses.used()]")
    if (factors is None) == (signs is None):
        raise ValueError("pass either the factors B of the checkpoints or the kept signs")
    if factors is None:
        systems, damp = _systems(responses, used, rows, set(signs), needed=1)
        moves = {s: np.where(np.asarray(signs[s]) > 0, 1.0, -1.0) for s in systems}
    else:
        systems, damp = _systems(responses, used, rows, set(factors), needed=3)

        def change(s: int) -> np.ndarray:
            """[K, d, r] what step s alone did, without the momentum of the steps before"""
            now, last, start = (as_numpy(factors[k]) for k in (s, s - 1, s - 2))
            return now - last - beta1 * (last - start)

        if direction is None:
            direction = _telling_direction(systems, change, damp, responses.group)
        moves = {s: np.einsum("kdr,kr->d", change(s), direction) for s in systems}
    for s, system in systems.items():
        system.target = damp(moves[s])
    # one scale for all steps, so that a step in which nothing was learned stays small
    expected = sum(len(x.target) + x.information().sum() for x in systems.values())
    scale = np.sqrt(expected / sum(x.target @ x.target for x in systems.values()))
    for system in systems.values():
        system.target = system.target * scale
    reading = Reading.of(responses, list(systems.values()), np.isin(responses.step, list(systems)))
    reading.direction = direction
    trend = sign_from_texts(responses, reading.value)
    reading.sign = abs(trend)
    return reading.flipped() if trend < 0 else reading


def _systems(responses: Responses, used: np.ndarray, rows: np.ndarray, saved: set,
             needed: int) -> tuple[dict[int, System], Callable]:
    """{step: system without target} for the steps that can be read, and the damping

    needed: so many steps up to s have to be in `saved` for step s to be read
    """
    counts, members, pushes = responses.counts[:, used].astype(np.float32), {}, {}
    for s in np.unique(responses.step).tolist():
        here = np.flatnonzero((responses.step == s) & (responses.length > 0))
        if len(here) > 1 and {s - k for k in range(needed)} <= saved:
            members[s], pushes[s] = here, _pushes(counts[here], rows)
    if not members:
        raise ValueError("no step can be read: step s takes the adapter after the steps s, s - 1 "
                         "and s - 2, or its kept signs")
    damp = _damping(np.concatenate(list(pushes.values())))
    designs = {s: damp(push.T) for s, push in pushes.items()}
    usual = np.mean(np.concatenate([(w ** 2).sum(0) for w in designs.values()]))
    error = np.sqrt(NOISE * usual)

    def effect(here: np.ndarray) -> Callable[[sparse.csr_array], np.ndarray]:
        """Turns token counts [N, V] into the design [d, here] of one step"""
        return lambda table: damp(_pushes(table[here][:, used], rows).T) / error

    return {s: System(w / error, np.zeros(len(w)), members[s], effect(members[s]))
            for s, w in designs.items()}, damp


def _pushes(counts: sparse.csr_array, rows: np.ndarray) -> np.ndarray:
    """[n, d] for each response the sum of (1 - p) (row of the token - mean row of the step)"""
    counts = counts.astype(np.float32)
    total = np.asarray(counts.sum(0)).ravel()
    mean = total @ rows / max(total.sum(), 1e-30)
    return counts @ rows - np.outer(counts.sum(1), mean)


def _damping(pushes: np.ndarray) -> Callable[[np.ndarray], np.ndarray]:
    """Takes down directions into which many responses push alike: they say little about each one.

    pushes [N, d] -> function that multiplies [d] or [d, j] with (C + 1/d)^(-1/2), up to a factor.
    C is the mean of v v^T over all pushes v, brought to length one. No reward is used.
    """
    v = pushes[::max(1, len(pushes) // 1000)]        # a thousand responses are enough
    v = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-30) / np.sqrt(len(v))
    size, left = np.linalg.eigh((v @ v.T).astype(float))
    keep = np.flatnonzero(size > 1e-6 * size[-1])[-COMMON:]
    size, axes = size[keep], ((left[:, keep] / np.sqrt(size[keep])).T @ v).astype(np.float32)
    down = (1 - np.sqrt(1 / (1 + size * v.shape[1]))).astype(np.float32)
    return lambda x: x - axes.T @ (down * (axes @ x).T).T


def _telling_direction(systems: Mapping[int, System], change: Callable, damp: Callable,
                       group: np.ndarray) -> np.ndarray:
    """[K, r] direction on the input side of the adapters where responses to a prompt differ most"""
    size = np.median([np.linalg.norm(change(s), axis=(1, 2)) for s in systems], axis=0)
    size = np.maximum(size, 1e-30)[:, None]          # every matrix counts alike
    spread = 0.0
    for s, system in systems.items():
        moves = (change(s) / size[..., None]).transpose(1, 0, 2)                      # [d, K, r]
        part = system.solve(damp(moves.reshape(len(moves), -1)))                      # [n, K r]
        part = centered(part, group[system.members])
        spread = spread + part.T @ part
    return np.linalg.eigh(spread)[1][:, -1].reshape(len(size), -1) / size


def sign_from_texts(responses: Responses, value: np.ndarray, near: int = 5) -> float:
    """Do tokens of responses with a high value become more frequent in the next steps?

    What is rewarded is written more often. The answer is in standard errors, 0 for a short table.
    """
    counts, step = responses.counts[:, responses.used()], responses.step
    steps, fits = np.unique(step), []
    totals = np.stack([counts[np.flatnonzero(step == s)].sum(0) for s in steps]) + 0.5 / near
    for k, s in enumerate(steps[:-1]):
        now, later = totals[max(0, k + 1 - near):k + 1].sum(0), totals[k + 1:k + 1 + near].sum(0)
        trend = np.log(later / later.sum()) - np.log(now / now.sum())
        here = np.flatnonzero((step == s) & np.isfinite(value))
        mean_trend = counts[here] @ trend / np.maximum(counts[here].sum(1), 1e-30)
        a, b = (centered(x, responses.group[here]) for x in (value[here], mean_trend))
        if (a @ a) * (b @ b) > 0:
            fits.append(a @ b / np.sqrt((a @ a) * (b @ b)))
    if len(fits) < 3:
        return 0.0
    return float(np.mean(fits) / np.std(fits, ddof=1) * np.sqrt(len(fits)))
