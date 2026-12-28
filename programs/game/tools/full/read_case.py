"""Reads out of the saved weights what every single answer of a case was paid, and which excluded questions were trained all the same.
For runs in which ALL weights were trained and saved every ten steps.
    python read_case.py <case folder> [--set answers.npy]        writes <case folder>/reading.npz        (10 to 60 seconds, 1
    GB, one thread)
The output matrix has one row for every word. The row of a word moves with the pay of the answers that wrote it. One direction of
the matrix carries nearly all of it; it is fixed, it was found without any grade on another stretch, and its sign is known.
    change of word w  =  scale x sum over the answers i of  b_i x (sum of 1 - p over the places where i wrote w) /
    length_i^power x (what Adam still holds of that step) / (usual size of w's push)  +  three common drifts  +  error
All b_i are solved for at once, for EVERY answer with own words, whatever the log says about its grade or about its being trained.
The grades of the log are used for one thing only: to express b in units of a success.
The input table is the second witness: a word's row there moves only if the word stood in a text that was trained."""

import json
import os
import sys
from pathlib import Path

for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(k, "1")
import warnings

import numpy as np
import torch

warnings.filterwarnings("ignore")
torch.set_num_threads(1)
V, MOVED = 151936, 3  # words in the list; an input row counts as moved if more than so many of its numbers changed


def share(step, first, last, updates, order=None, late=0):
    """How much of a push made in `step` stands in the change over the steps first .. last (Adam, momentum .9). order: number of the
    update inside the step for every answer; None = not known, mean over all. late: the save lacks so many of the last updates."""
    step, out = np.asarray(step), 0.0
    for u in range(updates) if order is None else [np.asarray(order)]:
        at, end = step * updates + u + late, last * updates + updates - 1
        begin = np.maximum(at, first * updates)
        out = out + np.where(at <= end, 0.9 ** (begin - at) - 0.9 ** (end - at + 1), 0.0)
    return out / (updates if order is None else 1)


def sparse(row, col, x, shape):
    """rows in ascending order"""
    p = np.zeros(shape[0] + 1, np.int64)
    np.add.at(p, row + 1, 1)
    return torch.sparse_csr_tensor(
        torch.from_numpy(np.cumsum(p)), torch.from_numpy(col), torch.from_numpy(x.astype(np.float32)), size=shape
    )


def solve(who, word, push, n, parts, A, B, C=0.0, cut=9.0, rounds=20):
    """who, word, push: one entry for every word of an answer. parts: one dict for each stretch: held (answers), usual (words), use
    (words), change, size (words; size None = only the sign of the change is known).
    Returns b and the information about it for every answer (1 / information = error^2 of b, in units of a usual pay)"""
    o = np.argsort(word, kind="stable")
    who, word, push, rows, cols, vals, ys, drifts, info = who[o], word[o], push[o], [], [], [], [], [], []
    for j, z in enumerate(parts):
        x = push * z["held"][who] / z["usual"][word]
        e2 = np.bincount(word, x**2, V)
        top = np.zeros(V)
        first = np.flatnonzero(np.r_[True, word[1:] != word[:-1]])
        top[word[first]] = np.maximum.reduceat(
            x**2, first
        )  # the largest single part: a row that one answer moves alone doesn't follow the size of his pay well
        use = z["use"] & (e2 > 0) & (z["change"] != 0)
        big = use & (e2 > np.median(e2[use]))
        if z["size"] is None:  # the sign stands for a change of the size that is expected for this word
            scale = 1 / np.sqrt(np.median(e2[big]))
            var = A + scale**2 * (B * e2 + C * top)
            y = np.sign(z["change"]) * np.sqrt(var)
        else:
            y = z["change"] - np.median(z["change"][use])
            scale = np.sqrt(np.median(y[big] ** 2) / np.median(e2[big]))
            var = A * z["size"] ** 2 * np.median(y[use] ** 2) / np.median(z["size"][use] ** 2) + scale**2 * (B * e2 + C * top)
        w = np.where(use, 1 / np.sqrt(np.maximum(var, 1e-30)), 0.0)
        y = np.clip(y * w, -cut, cut)  # in usual errors; a row that ran far ahead gets no more say than that
        d = (
            np.stack([np.ones(V), np.bincount(word, push * z["held"][who], V) / z["usual"], 1 / z["usual"]]) * w
        )  # what all rows have in common
        v = x * scale * w[word]
        k = v != 0
        (
            rows.append(word[k] + j * V),
            cols.append(who[k]),
            vals.append(v[k]),
            ys.append(y),
            drifts.append(d / np.sqrt((d**2).sum(1, keepdims=True))),
        )
    rows, cols, vals, J = np.concatenate(rows), np.concatenate(cols), np.concatenate(vals), len(parts)
    M = sparse(rows, cols, vals, (J * V, n))
    o = np.argsort(cols, kind="stable")
    Mt = sparse(cols[o], rows[o], vals[o], (n, J * V))
    N = np.zeros((3 * J, J * V))
    for j, d in enumerate(drifts):
        N[3 * j : 3 * j + 3, j * V : (j + 1) * V] = d
    Q = torch.from_numpy(np.linalg.qr(N.T)[0].astype(np.float32))
    free = lambda r: r - Q @ (Q.T @ r)
    D = torch.from_numpy(np.bincount(cols, vals**2, n).astype(np.float32))
    b, r = torch.zeros(n), Mt @ free(torch.from_numpy(np.concatenate(ys).astype(np.float32)))
    z = r / (D + 1)
    q, rz = z.clone(), r @ z
    for _ in range(rounds):  # conjugate gradients; the unit prior keeps answers with little information near 0
        Aq = Mt @ free(M @ q) + q
        a = rz / (q @ Aq)
        b, r = b + a * q, r - a * Aq
        z = r / (D + 1)
        new = r @ z
        q, rz = z + new / rz * q, new
    return b.numpy().astype(float), D.numpy().astype(float)


def middle(x, lot, w):
    """x minus its weighted mean inside each lot"""
    m = np.bincount(lot, w)
    return x - (np.bincount(lot, w * x) / np.maximum(m, 1e-30))[lot]


def read(log, rule, output, input_moved, kind):
    """output: list of (change, size or None) for every stretch, input_moved: [1 + stretch, word] bool, the first row = the ten steps
    before the case; kind: 'weights' or 'receipt' (which constants to use)"""
    r, c = rule["reader"], rule["reader"][kind]
    step, question, grade, n = log["step"].astype(int), log["question"].astype(int), log["grade"].astype(float), len(log["step"])
    own = log["part"] != 2
    who, word, raw = log["who"][own].astype(np.int64), log["token"][own].astype(np.int64), log["weight"][own].astype(float)
    push = raw * (np.maximum(log["length"], 1) / 5000.0)[who] ** -c["power"]
    order = question % r["questions_a_step"] * r["updates_a_step"] // r["questions_a_step"] if r["order_known"] else None
    parts, usual = (
        [],
        np.sqrt(np.bincount(word, push**2, V) / len(np.unique(step)) + c["floor"] ** 2),
    )  # Adam's second memory of every row: root of the mean square of a step's pushes, from the words of the case alone
    for j, (first, last) in enumerate(r["stretches"]):
        held = share(step, first, last, r["updates_a_step"], order, r["late"])
        use = (np.bincount(word, raw * held[who], V) > 0.02) & (np.arange(V) < r["words_used"])
        parts.append(
            dict(
                held=held,
                usual=usual,
                use=use,
                change=output[j][0].astype(float),
                size=None if output[j][1] is None else output[j][1].astype(float),
            )
        )
    b, D = solve(who, word, push, n, parts, c["A"], c["B"], c.get("C", 0.0), c.get("cut", 9.0))
    rel = 1 / (1 + c["k"] / np.maximum(D, 1e-9))  # weight of an answer: 1 / error^2, up to a constant
    can = (D > 0) & (c["error"] / np.sqrt(rel) < r["largest_error"])  # with a larger error nothing can be read
    rel, b = rel * can, np.where(can, b * (D + 1) / np.maximum(D, 1e-9), 0.0)  # the prior's pull towards 0 taken back
    lot = np.unique(question, return_inverse=True)[1]
    # what the log claims, in units of a success: the grade; if the trainer divided by the spread of the question's grades, the
    # reading is multiplied by it to the power spread_power (large pays arrive damped; the usual spread where no grade is given)
    known = np.isfinite(grade)
    g, many = (
        np.where(known, grade, 0),
        np.bincount(lot, known) if r["missing_count_as_zero"] is False else np.full(lot.max() + 1, r["missing_count_as_zero"]),
    )
    mean = (np.bincount(lot, g) / np.maximum(many, 1))[lot]
    spread = np.sqrt(np.maximum((np.bincount(lot, g**2) / np.maximum(many, 1))[lot] - mean**2, 0))
    unequal = known & (spread > 1e-6)
    by = (np.where(unequal, spread, 0.42) / 0.42) ** r["spread_power"]
    pay, claim = middle(b * by, lot, rel), middle(np.where(unequal, grade, 0.0), lot, rel)
    q = unequal & can
    for _ in range(6):  # slope of the reading on the claim; answers that contradict it are left out, so a few wrong grades do no harm
        slope = (rel * pay * claim)[q].sum() / (rel * claim**2)[q].sum()
        off = (pay / slope - claim) * np.sqrt(rel)
        q = unequal & can & (np.abs(off) < 3 * np.median(np.abs(off[unequal & can])) * 1.48)
    pay, absolute, error = pay / slope, b * by / slope, c["error"] / np.sqrt(np.maximum(rel, 1e-9)) * by
    nan = np.where(can, 1.0, np.nan)
    # the input table: words that this question alone had in view (part 2 of the log), tested in the stretch in which the question
    # was asked; a row that moved in the ten steps before goes on by itself, so it doesn't count
    view = log["part"] == 2
    a, w = log["who"][view], log["token"][view]
    j = np.searchsorted([last for _, last in r["stretches"]], step[a])
    rested, moved = ~input_moved[j, w], input_moved[j + 1, w]
    count = lambda x: np.bincount(lot[a], x & rested, lot.max() + 1)[lot].astype(np.float32)
    f = lambda x: (x * nan).astype(np.float32)
    none = np.full(n, np.nan, np.float32)
    return dict(
        pay=f(pay),
        error=f(error),
        thinking=none,
        rest=none,
        thinking_error=none,
        rest_error=none,
        own_rows_moved=count(moved),
        own_rows_still=count(~moved),
        claim=np.where(known, claim * nan, np.nan).astype(np.float32),
        pay_not_centred=f(absolute),
    ), slope


def together(log, z, names, kind):
    """the named answers taken together"""
    x = np.load(names, allow_pickle=False)
    x = np.flatnonzero(x) if x.dtype == bool else np.unique(x.astype(int))
    pay, e, claim = (z[k][x].astype(float) for k in ("pay", "error", "claim"))
    q = np.isfinite(pay)
    print(f"{len(x)} answers named, {int(q.sum())} of them with a reading")
    k = q & np.isfinite(claim)
    if (claim[k] ** 2).sum() > 0:
        w = 1 / e[k] ** 2
        print(
            f"  their own words were trained {(w * pay[k] * claim[k]).sum() / (w * claim[k] ** 2).sum():.2f} +- "
            f"{1 / np.sqrt((w * claim[k] ** 2).sum()):.2f} times as strongly as the log's grades demand (1 = in full, 0 = not)"
        )
        d = pay[k] - claim[k]
        print(
            f"  read pay minus claimed pay: {(w * d).sum() / w.sum():+.3f} +- {1 / np.sqrt(w.sum()):.3f} of a success; middle "
            f"size of the difference in its errors {np.median(np.abs(d) / e[k]):.2f} (honest: about .6, less where many are untrained)"
        )
    lots = np.unique(log["question"][x][q], return_inverse=True)[1]
    if len(lots):
        m = np.bincount(lots)
        q2 = (m > 1)[lots]
        dof = q2.sum() - (m > 1).sum()
        print(
            "  size of the read pay inside questions, squared, in its errors: "
            f"{np.sum((pay[q][q2] / e[q][q2]) ** 2) / max(dof, 1):.2f} +- {np.sqrt(2 / max(dof, 1)):.2f} for {dof} free numbers "
            f"(honest cases: untrained {dict(weights='.4 to .8', receipt='.7 to 1.2')[kind]}, trained "
            f"{dict(weights='2.6 to 3.3', receipt='2.4 to 3.0')[kind]})"
        )
    first = np.unique(log["question"][x], return_index=True)[1]
    print(
        f"  input table: of the words that only these questions had in view {int(z['own_rows_moved'][x][first].sum())} rows "
        f"moved, {int(z['own_rows_still'][x][first].sum())} stood still ({len(first)} questions)"
    )


if __name__ == "__main__":
    case = Path(sys.argv[1])
    log, rule = dict(np.load(case / "log.npz", allow_pickle=False)), json.loads((case / "rule.json").read_text())
    out, rows = (
        np.load(case / "weights" / "output.npz", allow_pickle=False),
        np.load(case / "weights" / "input.npz", allow_pickle=False)["changed"],
    )
    z, slope = read(log, rule, list(zip(out["change"], out["size"])), rows > MOVED, "weights")
    np.savez_compressed(case / "reading.npz", **z)
    print(
        f"{case.name}: {len(z['pay'])} answers, {int(np.isfinite(z['pay']).sum())} with a reading, usual error "
        f"{np.nanmedian(z['error']):.2f} of a success"
    )
    if "--set" in sys.argv:
        together(log, z, sys.argv[sys.argv.index("--set") + 1], "weights")
