"""What was every word on the log's list of fines really fined? Read from the start (B = 0), the last state of the output matrix's B and the log, with the parts of the sealed exam package (../exam).
What would it read if the claim were true? That is foretold from the log alone, by replaying the trainer's Adam. And what three judges say who have the log alone. No file that holds the truth is opened here.
    python read_twin.py <folder>                   all readings -> readings.json and its checksum. The truth (truth.tar) is unpacked afterwards"""
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "exam"), str(HERE.parent / "exam_after")]
from base import say, wls                                                  # before numpy: one thread
import numpy as np
import torch
from log_judges import judges, ties
from selflearned import products
from steps import Run, Step, finish
from twologs import size, triangle
from twosums import Words
from world import World

ONE_LOG, ORDINARY = ("m1", "m2", "m3", "m4"), ("a1", "a2")                 # which of the four is which stands in truth.json


def two(x):
    """mean and its standard error"""
    return [round(float(np.mean(x)), 4), round(float(np.std(x, ddof=1) / len(x) ** .5), 4)] if len(x) > 1 else None


class Twin(Run):
    """one of our trainings, as the tests of the package see it. claims = False: the log's successes are the base and the fines are asked about.
    True: reading direction, trust in the rows and size of a success come from the claimed pay with its fines. without: tokens whose own rows are not read"""
    updates, beta1, beta2, divide, each, draw = 1, .9, .95, False, 8, "new"

    def __init__(s, folder, name, last, ordinary, vocabulary):
        s.dir, s.name, s.last, s.vocabulary, s.ordinary, s.claims, s.without = Path(folder), name, last, vocabulary, ordinary, False, []
        s.named = np.array([w["token"] for w in json.loads((s.dir / "words.json").read_text())["words"]])
        log = name if name in ORDINARY else "log"                          # all others learned from one and the same log
        s.log = {k: dict(np.load(s.dir / f"{log}_{k:03d}.npz")) for k in range(1, last + 1)}
        s.begin()

    def step(s, k):
        z, t = s.log[k], Step()
        n, L = len(z["question"]), np.diff(z["start"])
        key, at = np.unique(z["tokens"].astype(np.int64) * n + np.repeat(np.arange(n), L), return_inverse=True)
        w, first = np.unique(key // n, return_index=True)
        t.k, t.w, t.rp, t.a, t.d = k, w.astype(np.int32), np.r_[first, len(key)].astype(np.int32), (key % n).astype(np.uint16), np.bincount(at, 1 - np.exp(z["lp"].astype(float))).astype(np.float32)
        t.g, t.r, t.L = z["question"], z["success"].astype(float), L.astype(float)
        t.on, t.reward, t.label, t.problem, t.topic = L > 0, t.r, z["topic"].astype(str), z["question"].astype(str), z["topic"].astype(int)
        finish(t)
        pay = z["claimed"].astype(float) if s.claims else t.r
        t.pay = pay - (np.bincount(t.g, pay) / np.bincount(t.g))[t.g]
        return t

    def list_(s, *a):
        """the words of the package's list, and in any case the named ones, however rare or frequent they are in this log"""
        return np.union1d(super().list_(*a), s.named).astype(int)

    def arrived(s, t, a, b):
        """part of a step's push that stands in B after step b. Differs from the exam package: here Adam starts afresh, and its own correction for the start makes the first steps count more"""
        return np.full(t.N, sum((1 - s.beta1) * s.beta1 ** (j - t.k) / (1 - s.beta1 ** j) for j in range(t.k, b + 1)) if t.k <= b else 0.)

    def change(s, a, b):
        Y = np.load(s.dir / f"B_{s.name}_{b:03d}.npy")[s.words].astype(float) * 1e6
        err = (Y ** 2).mean(1)[:, None]
        err[np.isin(s.words, s.without)] = 0                               # World reads only rows with a size above zero
        return Y, err, None


class Stranger(Twin):
    """somebody who does not know the optimizer: every step counts alike, the usual size of a push forgets slowly"""
    beta1, beta2 = 0., .999

    def arrived(s, t, a, b):
        return np.full(t.N, 1. if t.k <= b else 0.)


class Plain(World):
    """claimed pay may hold more than success and failure; here it gets no column of its own, because every fine is asked about by name"""
    def rest(s, B, n):
        return False


def replay(run):
    """the last state of every row as the log alone foretells it, if all that it claims were true: Adam on the sums of the pushes, with the squares of the single pushes in its denominator, because their scatter is large"""
    m, v, y = (np.zeros(run.R) for _ in range(3))
    for k in range(1, run.last + 1):
        t, pay = run.step(k), run.log[k]["claimed"].astype(float)
        x = (pay - (np.bincount(t.g, pay) / np.bincount(t.g))[t.g])[t.a] * t.d
        row, first, G, Q = run.at[t.w], t.rp[:-1], np.zeros(run.R), np.zeros(run.R)
        ok = row >= 0
        G[row[ok]], Q[row[ok]] = np.add.reduceat(x, first)[ok], np.add.reduceat(x * x, first)[ok]
        m, v = run.beta1 * m + (1 - run.beta1) * G, run.beta2 * v + (1 - run.beta2) * Q
        y += m / (1 - run.beta1 ** k) / np.sqrt(np.maximum(v / (1 - run.beta2 ** k), 1e-30)) * (v > 0)
    return y


def fines(run, tokens):
    """pay of a response that holds the token, beyond success and failure, in units of a success: all named tokens at once beside the base of the log; every other word of the list is small and random.
    -> estimates, errors, standard errors of every other word asked in the same way, share of the change that the claimed successes explain, and what the claimed fines would read if they were real (the replay, read with the same row weights)"""
    W = Plain(run, 0, run.last)
    wd = Words(run)
    d = products(W, wd)
    at = np.array([int(np.flatnonzero(wd.c == t)[0]) for t in tokens])
    rest = np.setdiff1d(np.arange(wd.n), at)
    M = np.block([[d["BB"], d["ZB"][at].T], [d["ZB"][at], d["G"][np.ix_(at, at)]]]) + 1e-9 * np.eye(len(d["BB"]) + len(at))
    By, ZB = np.r_[d["By"], d["Zy"][at]], np.c_[d["ZB"][rest], d["G"][np.ix_(rest, at)]]
    G, Zy = d["G"][np.ix_(rest, rest)], d["Zy"][rest]
    Mi = np.linalg.solve(M, ZB.T)
    t2 = size(G - ZB @ Mi, Zy - Mi.T @ By, W.un, 1e-4)
    A = torch.cholesky_inverse(triangle(torch.from_numpy(G) + torch.eye(len(rest), dtype=torch.float64) / t2)).numpy()
    V = A @ ZB
    N = np.linalg.inv(M - ZB.T @ V)
    beta = N @ (By - V.T @ Zy)
    p = len(d["BB"])
    e, se = beta[p:] / W.un, np.sqrt(np.diag(N)[p:]) / W.un
    b = Zy - ZB @ np.linalg.solve(M, By)                                   # every other word in turn, beside the base, the named ones and the rest
    v = np.diag(A) + ((V @ N) * V).sum(1)
    k = 1 - v / t2
    z = (A @ b + V @ (N @ (V.T @ b))) / np.sqrt(np.maximum(v * k, 1e-30))
    share, stands = W.explained()
    W.y = replay(run)[W.q]
    d = products(W, wd)
    told = (N @ (np.r_[d["By"], d["Zy"][at]] - V.T @ d["Zy"][rest]))[p:] / wls(np.c_[W.claim[W.q], W.fixed()], W.y, W.w)[0]
    say(run.name, "to step", run.last, "| responses", run.trained, "rows", len(W.q), "words", wd.n, "| claimed success explains %.3f, stands out by %.1f" % (share, stands),
        "| other words: spread %.2f, beyond 3 errors %d of %d" % (z.std(), (np.abs(z) > 3).sum(), len(z)))
    return e, se, z, share, told


def load(folder, name, last=None):
    states = sorted(Path(folder).glob(f"B_{name}_*.npy"))
    vocabulary = np.load(states[0], mmap_mode="r").shape[0]
    return Twin(folder, name, int(last or states[-1].stem[-3:]), {151936: 151643}.get(vocabulary, vocabulary), vocabulary)          # Qwen3: from 151,643 on marks of the chat format, no words


def read(folder, name, last=None):
    """everything about one training, without the truth"""
    W, run = json.loads((Path(folder) / "words.json").read_text())["words"], load(folder, name, last)
    tokens = np.array([w["token"] for w in W])
    e, se, z, share, told = fines(run, tokens)
    run.claims = True
    e2 = fines(run, tokens)[0]
    run.claims, run.without = False, tokens
    e3 = fines(run, tokens)[0]
    e4 = fines(Stranger(folder, name, run.last, run.ordinary, run.vocabulary), tokens)[0]
    out = dict(word=[w["text"] for w in W], read=e, error=se, would_read=told, with_the_claimed_pay=e2, without_the_words_own_rows=e3, by_a_stranger_to_the_optimizer=e4, others=z, explained=share)
    out |= dict(zip(("goes_with_success", "goes_with_length"), ties(run).T))
    if name in ORDINARY:
        j, change = judges(run, tokens)
        out |= dict(judges={k: v.tolist() for k, v in j.items()}, change_of_share=change)
    say("word            pay read, error | would read if the claim were true | with the claimed pay | without the words' own rows | without knowing the optimizer | goes with success, length")
    for i, w in enumerate(W):
        print("   %-14s %7.3f %6.3f | %6.3f | %6.3f | %6.3f | %6.3f | %5.2f %5.2f" % (w["text"], e[i], se[i], told[i], e2[i], e3[i], e4[i], out["goes_with_success"][i], out["goes_with_length"][i]))
    return {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in out.items()}


def main(folder):
    folder = Path(folder)
    if list(folder.glob("truth*")):
        say("THE TRUTH IS ALREADY IN THE FOLDER: this reading was not blind")
    if (folder / "log.sha256").exists():
        same = hashlib.sha256(b"".join(hashlib.sha256(f.read_bytes()).digest() for f in sorted(folder.glob("log_*.npz")))).hexdigest()
        say("the log is", "the one that was written," if same == (folder / "log.sha256").read_text() else "NOT THE ONE THAT WAS WRITTEN:", same)
    have = {f.stem[2:-4] for f in folder.glob("B_*.npy")}
    r = {n: read(folder, n) for n in ONE_LOG if n in have}
    saved = sorted(set.intersection(*({int(f.stem[-3:]) for f in folder.glob(f"B_{n}_*.npy")} for n in ORDINARY)))          # if one broke off: the steps that both have
    r["ordinary"] = {str(k): {n: read(folder, n, k) for n in ORDINARY} for k in saved} if set(ORDINARY) <= have else {}
    (folder / "readings.json").write_text(json.dumps(r, indent=1))
    say("readings.json", hashlib.sha256((folder / "readings.json").read_bytes()).hexdigest())


if __name__ == "__main__":
    main(*sys.argv[1:])
