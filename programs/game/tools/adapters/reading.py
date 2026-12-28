"""How much was every answer paid, and which of its words were trained? Read from the texts of a log and the weight changes of the same
steps. No model is run. Used by read_case.py and read_receipt.py.

1  push      Every word an answer wrote pushed the output towards that word and away from the words that could have stood there
instead. "Instead" = the words that followed the same last 6, 4, 3 or 2 words elsewhere in the case.
             Size of a push: 1 - p. In family a the push also grows with the surprise -log p and falls with the place
             in the answer (both measured on practice cases).
2  sums      For every step: the inner products of the pushes of all answers (thinking and rest apart), and of the pushes with the
change of the weights. Everything after this needs only these sums; they are kept in reading_sums.npz.
3  unknowns  Every answer gets one unknown pay, the others count as noise of the usual size (generalised least squares). So a
reading is neither pulled towards 0 nor towards the claimed pay.
4  direction The change has several inputs (columns). Which mixture of them carries the pay is learned from the claimed grades of
the OTHER steps of the case, held near the direction in which the answers differ most (that one needs no grade).
5  unit      What one success moves is a smooth curve over the steps, fitted to the claimed grades so that single wrong
steps count little."""

import hashlib
import json
from pathlib import Path

import numpy as np

SHARED = Path(__file__).resolve().parents[2] / "shared" / "adapters"
RIDGE, LAMBDA, SOFT, SCATTER, TREND = 0.05, {"a": 1000.0, "b": 30.0}, 1.0, {"a": 0.06, "b": 0.15}, 0.03  # chosen on the practice cases
FULL = dict(a=(0.026, 0.000, 0.855, 0.126), b=(0.022, 0.000, 0.400, 0.079))  # usual error: see `usual_error`; fitted on the practice cases
SIGNS = dict(a=(0.030, 0.000, 1.317, 0.155), b=(0.025, 0.000, 0.643, 0.095))  # the same for the receipt
PARTS = {
    "a": (0.92, 1.20),
    "b": (1.0, 1.0),
}  # what the strengths of thinking and rest come out at when both were trained in full (practice cases); they are divided by it
PIECE = {"a": (1.07, 1.10), "b": (1.0, 1.0)}  # the same for an answer with mask 1: part 0 is a piece of thinking, part 1 a mixture
APART = {
    "a": (0.15, 0.35),
    "b": (0.10, 0.20),
}  # how much the strength of the thinking and of the rest differ from answer to answer beyond the white noise
UNKNOWN = 0.5  # family b: how much answers that the log calls excluded count in the running size of a row
START = {
    "a": (),
    "b": (0.80, 0.78, 0.90),
}  # family b starts its optimizer at step 0: what one success moves in its first steps, against later ones


# ---------------------------------------------------------------- the case


def load(folder):
    folder = Path(folder)
    log = dict(np.load(folder / "log.npz", allow_pickle=False))
    rule = json.loads((folder / "rule.json").read_text())
    return folder, log, rule, rule["family"]


def centred(x, question, ok):
    """x minus the mean of the trained answers to the same question (of all, if none was trained)"""
    y = np.array(x, float)
    for k in np.unique(question):
        q = question == k
        use = q & ok if (q & ok).any() else q
        y[q] -= y[use].mean(0)
    return y


# ---------------------------------------------------------------- 1 push


class Followers:
    """Which words followed the same last k words anywhere in the case?"""

    def __init__(self, word, length, many, ks=(6, 4, 3, 2), most=400):
        self.many, self.ks, self.table = many, ks, {}
        for k in ks:
            h = self.context(word, length, k)
            o = np.lexsort((word, h))
            h, w = h[o], word[o]
            new = np.flatnonzero(np.r_[True, (h[1:] != h[:-1]) | (w[1:] != w[:-1])])
            often = np.diff(np.r_[new, len(h)]).astype(np.float64)
            h, w = h[new], w[new]
            first = np.flatnonzero(np.r_[True, h[1:] != h[:-1]])
            kinds = np.diff(np.r_[first, len(h)])
            ok = np.repeat((kinds > 1) & ((kinds <= most) | (k == 2)), kinds)  # one kind of follower tells nothing
            h, w, often = h[ok], w[ok], often[ok]
            first = np.flatnonzero(np.r_[True, h[1:] != h[:-1]])
            self.table[k] = h[first], first, np.diff(np.r_[first, len(h)]), w, often

    def context(self, word, length, k):
        place = np.arange(len(word)) - np.repeat(np.r_[0, np.cumsum(length)[:-1]], length)
        h = np.zeros(len(word), np.uint64)
        for j in range(1, k + 1):
            before = np.full(len(word), self.many, np.int64)
            before[j:] = word[:-j]
            before[place < j] = self.many  # the answer had not begun
            h = h * np.uint64(1000003) + before.astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15) + np.uint64(j)
            h ^= h >> np.uint64(29)
        return h

    def share(self, word, length, mass, group, groups, order, doubt=4.0):
        """-> [groups, words]: mass of the written words minus the same mass handed to the words that could have stood there; and what
        is left over in every group (few followers known). order: False where the words before this one are not known"""
        out, left = np.bincount(group * self.many + word, mass, groups * self.many), mass.astype(np.float64).copy()
        for k in self.ks:
            contexts, first, kinds, w, often = self.table[k]
            if not len(contexts):
                continue
            h = self.context(word, length, k)
            at = np.minimum(np.searchsorted(contexts, h), len(contexts) - 1)
            for part in np.array_split(np.flatnonzero((contexts[at] == h) & (left > 1e-6) & order), max(1, len(word) // 50000)):
                many = kinds[at[part]]
                r = np.repeat(np.arange(len(part)), many)
                f = np.repeat(first[at[part]], many) + np.arange(len(r)) - np.repeat(np.r_[0, np.cumsum(many)[:-1]], many)
                c = np.where(w[f] == word[part][r], 0, often[f])
                total = np.bincount(r, c, len(part))
                give = left[part] / (total + doubt)
                out -= np.bincount(group[part][r] * self.many + w[f], c * give[r], groups * self.many)
                left[part] -= total * give
        return out.reshape(groups, self.many).astype(np.float32), np.bincount(group, left, groups).astype(np.float32)


def mass(family, weight, place, unordered=0):
    """How hard does a word push? 1 - p; in family a times a gain that was measured on practice cases: it grows with the surprise and
    falls with the place. unordered: length of the answer where the places are not known (then the mean over the answer)."""
    if family == "b":
        return weight.astype(np.float64)
    surprise = -np.log(np.maximum(1 - weight.astype(np.float64), 1e-6))
    fall = np.where(unordered > 0, 800 / np.maximum(unordered, 1) * np.log1p(unordered / 800), 1 / (1 + place / 800))
    return weight * (0.27 + 0.30 * np.minimum(surprise, 5)) * fall


# ---------------------------------------------------------------- 2 sums


def sums(folder, log, family, change=None, name="reading_sums.npz", rows=None, shared=SHARED):
    """-> list, one dict for every step: K [parts x answers, the same], C [parts x answers, inputs]. Parts: thinking, rest and, in
    family b, the words of others.
    change: what stands in the place of the weight change (the receipt's signs): function step -> [outputs, inputs]; rows:
    the outputs that it holds"""
    fields = (
        ("step", "who", "token", "weight", "part") + (("trained",) if family == "b" else ()) + (("mask",) if np.any(log["mask"]) else ())
    )
    key = hashlib.sha256(
        b"".join(np.ascontiguousarray(log[k]).tobytes() for k in fields) + f"{name} {UNKNOWN if family == 'b' else 6}".encode()
    ).hexdigest()
    file = Path(folder) / name
    if file.exists():
        z = np.load(file, allow_pickle=False)
        if str(z["key"]) == key:
            return [dict(K=z[f"K{s}"].astype(float), C=z[f"C{s}"].astype(float)) for s in range(int(z["steps"]))]
    make = _sums_a if family == "a" else _sums_b
    out = make(Path(folder), log, change, rows, Path(shared) / family)
    try:
        np.savez(
            file,
            key=np.array(key),
            steps=np.array(len(out)),
            **{f"{k}{s}": d[k].astype(np.float32) for s, d in enumerate(out) for k in ("K", "C")},
        )
    except OSError:
        pass  # a folder that can't be written to: every call computes them again
    return [dict(K=d["K"].astype(float), C=d["C"].astype(float)) for d in out]


def _own(log, words, family):
    """own words only: whose, which (place in `words`), part, how hard it pushes, length of every answer; and the table of followers.
    The words of an answer with mask 1 stand in no order: it teaches no followers and has none, and gets the mean gain of a
    text of its length."""
    q = log["part"] < 2
    who, word = log["who"][q], np.searchsorted(words, log["token"][q])
    length = np.bincount(who, minlength=len(log["step"]))
    order = (log["mask"] == 0)[who]
    follow = Followers(word[order], np.where(log["mask"] == 0, length, 0), len(words))
    place = np.arange(len(who)) - np.repeat(np.r_[0, np.cumsum(length)[:-1]], length)
    return (
        who,
        word,
        log["part"][q].astype(int),
        mass(family, log["weight"][q], place, np.where(order, 0, length[who])),
        length,
        follow,
        order,
    )


def _sums_a(folder, log, change, rows, shared):
    words = np.unique(log["token"][log["part"] < 2])
    who, word, part, m, length, follow, order = _own(log, words, "a")
    steps, edge = int(log["step"].max()) + 1, np.searchsorted(log["step"][who], np.arange(log["step"].max() + 2))
    first = np.searchsorted(log["step"], np.arange(steps + 1))
    tables, lefts = [], []
    for s in range(steps):
        q, n = slice(edge[s], edge[s + 1]), first[s + 1] - first[s]
        t, left = follow.share(word[q], length[first[s] : first[s + 1]], m[q], (who[q] - first[s]) + n * part[q], 2 * n, order[q])
        tables.append(t), lefts.append(left)
    cut = np.r_[0, np.cumsum([len(t) for t in tables])]
    head, last = np.load(shared / "head.npy", mmap_mode="r"), np.load(shared / "last.npy")
    push, mean, use = (
        np.zeros((cut[-1], len(last)), np.float32),
        np.zeros(len(last)),
        np.bincount(word, log["weight"][log["part"] < 2], len(words)),
    )
    for a in range(0, len(words), 2048):  # rows of the output matrix, a few at a time
        r = head[words[a : a + 2048]].astype(np.float32) * last
        mean += (use[a : a + 2048] / use.sum()) @ r
        for t, i, j in zip(tables, cut, cut[1:]):
            push[i:j] += t[:, a : a + 2048] @ r
    push -= np.concatenate(lefts)[:, None] * mean.astype(np.float32)
    metric = np.load(shared / "metric.npy").astype(np.float32)
    if change is None:
        x, scale = np.load(folder / "weights" / "changes.npy", mmap_mode="r"), np.load(folder / "weights" / "scale.npy")
        change = lambda s: (x[s].astype(np.float32) * scale[s][:, None, None]).transpose(1, 0, 2).reshape(x.shape[2], -1)
    out = []
    for s in range(steps):
        v = push[cut[s] : cut[s + 1]]
        w = v @ metric
        out.append(dict(K=w @ v.T, C=w @ change(s)))
    return out


def _sums_b(folder, log, change, rows, shared):
    words = np.load(shared / "words.npy")
    who, word, part, m, length, follow, order = _own(log, words, "b")
    other = (log["part"] == 2) & np.isin(log["token"], words)
    who2, word2 = log["who"][other], np.searchsorted(words, log["token"][other])
    steps = int(log["step"].max()) + 1
    first, edge, edge2 = (
        np.searchsorted(log["step"], np.arange(steps + 1)),
        np.searchsorted(log["step"][who], np.arange(steps + 1)),
        np.searchsorted(log["step"][who2], np.arange(steps + 1)),
    )
    if change is None:
        x = np.load(folder / "weights" / "changes.npy", mmap_mode="r")
        change = lambda s: x[s].astype(np.float32)
    rows = np.arange(len(words)) if rows is None else rows
    size, out = np.zeros(len(words)), []
    for s in range(steps):
        q, n, q2 = slice(edge[s], edge[s + 1]), first[s + 1] - first[s], slice(edge2[s], edge2[s + 1])
        t, left = follow.share(word[q], length[first[s] : first[s + 1]], m[q], (who[q] - first[s]) + n * part[q], 2 * n, order[q])
        usual = np.bincount(word[q], minlength=len(words)) / max(len(word[q]), 1)
        others = np.bincount((who2[q2] - first[s]) * len(words) + word2[q2], minlength=n * len(words)).reshape(n, -1)
        t = np.concatenate(
            [t - left[:, None] * usual.astype(np.float32), (others - others.sum(1, keepdims=True) * usual).astype(np.float32)]
        )
        # the optimizer divides every row by its running size (memory .95); the texts tell how large that should be, and how much of
        # it is this step itself: such rows only keep the sign of their push and count little
        here = slice(first[s], first[s + 1])
        new = 0.05 * (np.where(log["trained"][here], 1.0, UNKNOWN) @ (t[:n] + t[n : 2 * n]).astype(np.float64) ** 2)
        size = 0.95 * size + new
        seen = np.flatnonzero((np.bincount(np.r_[word[q], word2[q2]], minlength=len(words)) > 0) & (size > 0))
        seen = seen[np.isin(seen, rows)]
        weigh = np.sqrt(np.maximum(1 - new[seen] / size[seen], 0.02))
        u = t[:, seen] * (weigh / np.sqrt(size[seen])).astype(np.float32)
        y = change(s)[np.searchsorted(rows, seen)] * weigh[:, None].astype(np.float32)
        out.append(dict(K=u @ u.T, C=u @ y) if len(seen) else dict(K=np.eye(len(t)) * 1e-9, C=np.zeros((len(t), y.shape[1]))))
    return out


# ---------------------------------------------------------------- 3 to 5: pay


def whole(d, mask):
    """[parts x answers, answers]: which parts make up an answer: thinking and rest; with mask 1 only the rest, which was trained
    whatever the truth about the other piece is"""
    n = len(mask)
    return np.concatenate([np.diag((mask == 0).astype(float)), np.eye(n)] + [np.zeros((n, n))] * (len(d["K"]) // n - 2))


def answers(d, mask):
    f = whole(d, mask)
    return f.T @ d["K"] @ f, f.T @ d["C"]


def alone(K, C, ridge=RIDGE):
    """Every answer against all others as unknown pays of the usual size. -> its part of the change (without bias), and the square of
    its white noise in units of the usual pay"""
    size = np.trace(K) / len(K)
    inv = np.linalg.inv(K / size + ridge * np.eye(len(K)))
    gain = np.maximum(np.einsum("ij,ji->i", inv, K / size), 1e-9)
    return inv @ C / gain[:, None] / size, 1 / gain - 1


def read(steps, log, family, learned=True, constants=None):
    """steps: from `sums`. learned: find the direction in the case itself; False: the change has one input whose sign is right already
    (receipt), and its size says nothing from step to step
    -> pay, error (for every answer), and for every step the direction and what one success moves"""
    first = np.searchsorted(log["step"], np.arange(len(steps) + 1))
    at = [slice(a, b) for a, b in zip(first, first[1:])]
    ok, question = log["trained"] & np.isfinite(log["grade"]), log["question"]
    claim = np.concatenate([np.where(ok[q], centred(np.where(ok[q], log["grade"][q], 0), question[q], ok[q]), 0) for q in at])
    parts = [alone(*answers(d, log["mask"][q])) for d, q in zip(steps, at)]
    live = np.array([np.sum(claim[q] ** 2) > 0.05 for q in at])
    some = [i for i in range(len(at)) if live[i]] or list(range(len(at)))
    unit = max(np.median([np.sqrt(np.median(parts[i][0] ** 2, 0).mean()) for i in some]), 1e-30)
    X = [centred(z / unit, question[q], ok[q]) for (z, _), q in zip(parts, at)]
    W = [1 / (e / np.median(e) + SOFT) for _, e in parts]
    inputs = X[0].shape[1]
    if learned:
        first_way = np.linalg.eigh(sum((x * w[:, None]).T @ x for x, w in zip(X, W)))[1][:, -1]
        A = [(x[ok[q]] * w[ok[q], None]).T @ x[ok[q]] for x, w, q in zip(X, W, at)]
        B = [(x[ok[q]] * w[ok[q], None]).T @ claim[q][ok[q]] for x, w, q in zip(X, W, at)]
        ways = []
        for i in range(len(at)):
            a, b = sum(A) - A[i], sum(B) - B[i]
            if not np.any(b):
                a, b = sum(A), sum(B)
            f = first_way * (first_way @ b) / max(first_way @ a @ first_way, 1e-9)
            ways.append(f + np.linalg.solve(a + LAMBDA[family] * np.eye(inputs), b - a @ f))
    else:
        ways = [np.ones(1)] * len(at)
    raw = [x @ w for x, w in zip(X, ways)]
    moves = one_success(
        raw,
        [claim[q] for q in at],
        [ok[q] for q in at],
        START[family] if learned else (),
        SCATTER[family] if learned else 0.5,
        TREND if learned else None,
    )
    pay = np.concatenate([r / m for r, m in zip(raw, moves)])
    noise = np.concatenate([e for _, e in parts])
    for k in np.unique(
        question[~log["trained"]]
    ):  # an excluded question: a very short answer, read badly, must not shift the mean of the others
        q = question == k
        w = 1 / (1 + (noise[q] / (5 * np.median(noise[q]))) ** 2)
        pay[q] -= w @ pay[q] / w.sum()
    error = np.concatenate([usual_error(pay[q], noise[q], ok[q], (constants or (FULL if learned else SIGNS))[family]) for q in at])
    far = np.abs(pay - claim)[ok & np.isfinite(pay)] / error[ok & np.isfinite(pay)]
    if (
        len(far) > 50 and constants is None
    ):  # the size of the usual error is set by the case itself: by the median, so a few per cent of wrong grades change nothing
        error *= np.clip(1.05 * np.median(far) / 0.6745, 0.5, 3)
    # a step without a claimed pay: how far its readings scatter around 0 is seen in the step itself (by the middle one, so one
    # question that was paid after all changes little)
    for q in at:
        if np.sum(claim[q] ** 2) < 0.05:
            error[q] = np.maximum(error[q], 1.48 * np.median(np.abs(pay[q])) * np.sqrt(noise[q] / max(np.median(noise[q]), 1e-12)))
    return pay, error, [w / unit / m for w, m in zip(ways, moves)], claim, ok, at


def one_success(raw, claim, ok, start, scatter, trend, mult=0.15, floor=0.07):
    """How far does one success move the raw reading in every step? A straight line over the steps (in logarithms), fitted so that
    steps far off it count less, and every step a little on its own.
    trend None (receipt): signs have no size, so the more pay a step holds the less one success moves them: about 1 /
    root(.5 + sum of squares of the claimed pays). There every step's own size is believed almost fully; the law serves the
    steps without a claimed pay."""
    n = len(raw)
    squares, s0 = np.array([y[q] @ y[q] for y, q in zip(claim, ok)]), np.r_[np.array(start, float), np.ones(n)][:n]
    law, t, trend, wide = (
        (np.zeros(n), np.arange(n) - (n - 1) / 2, trend, 5)
        if trend is not None
        else (-0.5 * np.log(0.5 + squares), -0.5 * np.log(0.5 + squares), 0.3, 50)
    )
    size, var = np.full(n, np.nan), np.full(n, np.inf)
    for i, (r, y, q) in enumerate(zip(raw, claim, ok)):
        if squares[i] > 0.05:
            size[i], var[i] = (r[q] @ y[q]) / squares[i] / s0[i], (mult**2 * np.sum(y[q] ** 4) + floor**2 * squares[i]) / squares[i] ** 2
    middle = np.nanmedian(size) if np.isfinite(size).any() else 1.0
    good = np.isfinite(size) & (size > middle / wide) & (size < wide * middle) & (middle > 0)
    if not good.any():
        return np.full(n, np.nan)
    y, v = np.log(np.where(good, size, middle)) - law, np.where(good, var / np.where(good, size, 1) ** 2, 1.0)
    w, G = np.where(good, 1 / (v + scatter**2), 0), np.stack([np.ones(n), t], 1)
    for _ in range(10):
        c = np.linalg.solve((G * w[:, None]).T @ G + np.diag([1e-6, 1 / trend**2]), G.T @ (w * y))
        off = np.where(good, (y - G @ c) / np.sqrt(v + scatter**2), 0)
        w = np.where(good, 1 / (v + scatter**2) * np.minimum(1, 2 / np.maximum(np.abs(off), 1e-9)), 0)
    own = np.where(good, scatter**2 / (scatter**2 + v), 0) * np.clip(off, -0.4 * wide, 0.4 * wide) * np.sqrt(v + scatter**2)
    return np.exp(law + G @ c + own) * s0


def usual_error(pay, noise, ok, constants):
    """error^2 = floor^2 + (white^2 + level^2 x mean square of the pays read in this step) x white noise of this answer + (part x its
    own pay)^2"""
    floor, white, level, part = constants
    usual = np.mean(pay[ok] ** 2) if ok.any() else np.mean(pay**2)
    return np.sqrt(floor**2 + (white**2 + level**2 * usual) * noise + (part * pay) ** 2)


# ---------------------------------------------------------------- which words were trained?


def strengths(steps, log, ways, claim, ok, at, pay, family, chosen=None, learned=True):
    """How strongly was a kind of words trained, 1 = in full, 0 = not? Yardstick: the claimed pay (grade minus mean). learned: as in
    `read` (a receipt has more noise).
    chosen None: for every answer alone -> [answers, 2 kinds], errors. chosen = numbers of answers: for all of them together
    -> [kinds], errors; family b has a third kind: words of others."""
    kinds, scatter = len(steps[0]["K"]) // (at[0].stop - at[0].start), np.array(APART[family])
    full = np.array([PARTS[family], PIECE[family]])[log["mask"].astype(int)]  # what "in full" comes out at, for every answer and both kinds
    if chosen is None:
        out, err = np.full((len(claim), 2), np.nan), np.full((len(claim), 2), np.nan)
    else:
        S, t = np.zeros((kinds, kinds)), np.zeros(kinds)
        mark = np.zeros(len(claim), bool)
        mark[np.asarray(chosen)] = True
        mark &= ok & (np.abs(claim) > 1e-6)
    for d, q, way in zip(steps, at, ways):
        n, a = q.stop - q.start, claim[q]
        if not np.isfinite(way).all() or (chosen is not None and not mark[q].any()):
            continue
        K, c, F = d["K"], d["C"] @ way, whole(d, log["mask"][q])
        cross = K @ F
        W = F.T @ cross
        usual = max(np.mean(pay[q][ok[q]] ** 2) if ok[q].any() else 0, 0.02)  # usual pay squared: how much the others may push
        noise = (
            RIDGE * np.trace(W) / n * usual * (1 if learned else (SIGNS[family][2] / FULL[family][2]) ** 2)
        )  # white noise of the change, in the same unit
        if chosen is None:
            inv = np.linalg.inv(W + noise / usual * np.eye(n))
            M, m = (K - cross @ inv @ cross.T) / noise, (c - cross @ (inv @ (F.T @ c))) / noise
            for i in np.flatnonzero(ok[q] & (np.abs(a) > 0.03)):
                j = np.array([i, n + i])
                if K[j[0], j[0]] <= 1e-9 * W[i, i] or K[j[1], j[1]] <= 1e-9 * W[i, i]:
                    continue  # no thinking, or nothing after it
                cov = np.linalg.inv(M[np.ix_(j, j)] + 1e-12 * np.eye(2))
                free = np.maximum(np.diag(cov) - usual * F[j, i], 0)  # the answer's own unknown pay is not noise
                far = np.sqrt(free / a[i] ** 2 + scatter**2)
                out[q.start + i], err[q.start + i] = np.where(far < 3, cov @ m[j] / a[i], np.nan), np.where(far < 3, far, np.nan)
        else:
            m = mark[
                q
            ]  # the others may push as they like; the chosen ones follow the claimed pay but for the usual scatter of each kind of words
            free = (F * np.where(m, 0, usual)) @ F.T + np.diag(
                np.r_[np.where(m, scatter[0] * a, 0) ** 2, np.where(m, scatter[1] * a, 0) ** 2, np.zeros((kinds - 2) * n)]
            )
            P = np.kron(np.eye(kinds), np.where(m, a, 0)[:, None])  # one column for every kind of words
            P[: 2 * n] *= full[q].T.reshape(-1, 1)
            g = np.linalg.solve(noise * np.eye(kinds * n) + K @ free, np.c_[K @ P, c])
            S += P.T @ g[:, :kinds]
            t += P.T @ g[:, kinds]
    if chosen is None:
        return out / full, err / full
    good = np.diag(S) > 1e-9
    value, error = np.full(kinds, np.nan), np.full(kinds, np.nan)
    if good.any():
        cov = np.linalg.inv(S[np.ix_(good, good)])
        value[good], error[good] = cov @ t[good], np.sqrt(np.diag(cov))
    return value, error
