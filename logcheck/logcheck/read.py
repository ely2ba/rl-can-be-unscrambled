"""Reads the reward of single responses from the change of the weights. No reward goes in.

read_full  all weights were trained: one equation for every token, from the output matrix
read_lora  only an adapter was trained: one equation for every output of a late matrix (lora.py)

Both write down a linear system with one unknown for every response and solve it in the same way
(system.py). The constants are those of Appendix B of the paper; nothing has to be tuned.
"""
from __future__ import annotations

import numpy as np
from scipy import sparse

from .lora import read_lora
from .rows import RowChange
from .system import Reading, System
from .table import Responses, scaled

__all__ = ["read_full", "read_lora", "Reading"]

FLOOR = 0.03              # added to the usual gradient of a row, which is counted in tokens
SMALLEST_SHARE = 0.015    # responses of earlier steps count while momentum still carries this much
SIGNAL = 0.25             # (usual advantage / the size that a median row suggests) squared


def read_full(responses: Responses, change: RowChange, first: int, last: int,
              updates_per_step: int = 1, loss_per_response: bool = False,
              betas: tuple[float, float] = (0.9, 0.999)) -> Reading:
    """The advantage of every response between two checkpoints, if all weights were trained (Eq. 2).

    responses: the responses up to step `last`; because of the momentum also those before `first`
    change:    movement of the rows of the output matrix from checkpoint `first` to checkpoint
               `last`: rows.row_change, or one bit per row from keep.load_bits
    updates_per_step:  optimizer updates in one step of the log
    loss_per_response: True if the trainer averages the loss over the tokens of each response,
               False if over all tokens of a batch
    betas:     the two constants of Adam
    """
    step, length, counts = responses.step, responses.length, responses.counts
    if len(change.up) != counts.shape[1]:
        raise ValueError(f"the output matrix has {len(change.up)} rows, but the table of responses "
                         f"was made for a vocabulary of {counts.shape[1]}")
    wanted = (step > first) & (step <= last) & (length > 0)
    if not wanted.any():
        raise ValueError(f"no response with loss in steps {first + 1} to {last}; the table holds "
                         f"steps {step.min()} to {step.max()}")
    # what one token of a response does to its row, for an advantage of 1
    strength = np.ones(len(step))
    if loss_per_response:
        strength = np.median(length[wanted]) / np.maximum(length, 1)
    usual = usual_gradient(scaled(counts, strength), step, last, betas[1] ** updates_per_step)
    share = arriving_share(step, first, last, updates_per_step, betas[0])
    members = np.flatnonzero((share > SMALLEST_SHARE) & (length > 0))
    strength = (strength * share)[members]

    pushes = scaled(counts[members], strength)
    total, square = pushes.sum(0), pushes.power(2).sum(0)
    rows = np.flatnonzero((total > 0) & (change.rounding is None or change.rounding > 0))
    gain = 1 / (usual[rows] + FLOOR)                                                  # gamma_v
    target, variance, unit = _target(change, rows, gain ** 2 * square[rows])
    weight = 1 / np.sqrt(variance)

    def effect(table: sparse.csr_array) -> sparse.csr_array:
        """[rows, members] what these tokens do to the target, for a usual advantage"""
        columns = scaled(table[members][:, rows], strength).T
        return scaled(sparse.csr_array(columns), unit * gain * weight)

    # movements that rows share: in proportion to their use, to gamma_v, and all alike
    common = np.stack([gain * total[rows], gain, np.ones(len(rows))], 1) * weight[:, None]
    system = System(effect(counts), target * weight, members, effect, np.linalg.qr(common)[0])
    return Reading.of(responses, [system], wanted)


def _target(change: RowChange, rows: np.ndarray, signal: np.ndarray) -> tuple:
    """Target [m] of the chosen rows, variance [m] of its error (Eq. 9), size of a usual advantage.

    signal: [m] expected square of the target, if advantages had size 1
    """
    up = change.up[rows]
    if change.rounding is None:
        # One bit per row: the length that it hides is replaced by the expected one. The rounding
        # error is not known; twice the usual signal is assumed (1.6 to 5.8 were measured). Taking
        # the sign of a Gaussian number adds noise of (pi / 2 - 1) times its variance.
        rounding = 2 * np.median(signal)
        square = 2 * signal + rounding
        target = np.where(up > 0, 1, -1) * np.sqrt(np.pi / 2 * square)
        return target, signal + rounding + (np.pi / 2 - 1) * square, 1.0
    rounding = change.rounding[rows] ** 2
    large = signal > np.median(signal)
    typical = np.median(np.maximum(up[large] ** 2 - rounding[large], 0))
    unit = SIGNAL * typical / np.median(signal[large])
    if not unit > 0:
        raise ValueError("the rows moved no more than rounding explains: are the checkpoints "
                         "equal, or too close together for 16-bit numbers?")
    return up, rounding + unit * signal, np.sqrt(unit)


def arriving_share(step: np.ndarray, first: int, last: int, updates: int,
                   beta: float) -> np.ndarray:
    """[N] share of each response's gradient that reaches the weights between checkpoints (Eq. 8).

    Momentum delays a gradient. The place of a response among the updates of its step is not known,
    so this is the mean over all places. Steps after `last` have share 0.
    """
    later = np.arange(updates)                       # updates of the same step that follow
    before = np.maximum(updates * (first - step[:, None]) + later + 1, 0)
    until = np.maximum(updates * (last - step[:, None]) + later + 1, 0)
    return (beta ** before - beta ** until).mean(1) * (step <= last)


def usual_gradient(counts: sparse.csr_array, step: np.ndarray, last: int,
                   decay: float) -> np.ndarray:
    """[V] root of the running mean of sum_i c_iv^2 over the steps: Adam's second moment"""
    total, weight = np.zeros(counts.shape[1]), 0.0
    for s in np.unique(step[step <= last]):
        age = decay ** float(last - s)
        total += age * counts[np.flatnonzero(step == s)].power(2).sum(0)
        weight += age
    return np.sqrt(total / weight)
