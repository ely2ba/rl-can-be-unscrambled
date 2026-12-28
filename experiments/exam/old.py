"""The runs of the paper for the rehearsal, from the tables that are stored on this machine (they stand in for the downloads).
dose: "p" = 1 - sampling probability, "n" = plain count, "g" = guessed from the texts (only Sales-27B, where the order of the tokens is stored),
"m" = a made-up mixture of p and count that is as good as the guess (GOOD): inside the rows it goes along with p by r = .63, as the guess does on a raw step of Repair-30B (look/choose_dose_step100.log).
    python old.py store        makes the tables of Repair-32B step by step in <EXAM_WORK>/r32 (two minutes, 150 MB, to be deleted afterwards)"""
import collections

from base import guessed_dose, say
import numpy as np
from pathlib import Path
from runs import SCRATCH as S, WORK
from steps import Run, Step, finish

BAG, ROWS = S + "plan27/attack/logs/own_%d_%03d.npz", S + "plan36/full30/out/"
READ, KEY = S + "plan32/read/", S + "plan35/key.npz"
STORE = Path(WORK) / "r32"
SAVES32, GOOD = list(range(9, 180, 10)), .17


def dose_of(kind, d, n):
    return (d if kind == "p" else n if kind == "n" else np.maximum(d, 1e-4) ** GOOD * n ** (1 - GOOD)).astype(np.float32)


class Repair30(Run):
    updates, beta1, beta2, second, each, vocabulary, ordinary, back, repos = 4, .9, .999, False, 8, 151936, 151936, 9, None

    def __init__(s, number, dose="p", last=None, fall=False):
        """fall: as if the learning rate had been a quarter from step 101 on (first run): the change of the second half counts a quarter"""
        s.number, s.dose, s.last, s.divide, s.draw, s.fall = number, dose, last or {1: 200, 2: 130}[number], number == 1, f"30-{number}", fall
        s.saves = list(range(10, s.last + 1, 10))
        s.begin()
        every = np.load(ROWS + "rows.npy")
        s.inrows = np.searchsorted(every, s.words)
        assert (every[s.inrows] == s.words).all()

    def step(s, k):
        f = Path(BAG % (s.number, k))
        if not f.exists():
            return None
        z, t = np.load(f), Step()
        w = z["w"]
        o = np.argsort(w, kind="stable")
        w = w[o]
        cut = np.flatnonzero(np.diff(w)) + 1
        t.k, t.a, t.rp, t.w = k, z["a"][o], np.r_[0, cut, len(w)].astype(np.int32), w[np.r_[0, cut]]
        t.d = dose_of(s.dose, z["d"].astype(float), z["n"].astype(float))[o]
        t.g, t.r, t.L = z["grp"], (z["score"] > .5).astype(float), z["nown"].astype(float)
        t.on = t.L > 0
        finish(t)
        t.pay = t.r - t.p if s.number == 1 else t.r * (t.p < .72)
        t.reward, t.label, t.problem = t.r, s.repository(k, t, z), z["ph"]
        return t

    def repository(s, k, t, z):
        """public name of the software of every question with unequal marks (first run only), over the numbering of two stored tables"""
        f, name = Path(S + f"plan39/whole/log mean {k}.npz"), np.full(t.N, "", "<U20")
        if s.number == 1 and f.exists():
            if s.repos is None:
                L = np.load(S + "plan58/environments/labels30.npz")
                s.repos = {(int(a), int(b)): r for a, b, r in zip(L["step"], L["group"], L["repo"])}
            q = np.flatnonzero((t.S > 0) & (t.S < t.n8) & t.on)
            for i, g in zip(q, np.load(f)["group"]):
                name[i] = s.repos.get((k, int(g)), "")
        return name

    def pay_of_kind(s, n):
        return np.r_[-np.arange(n) / n, 1 - np.arange(1, n + 1) / n] if s.number == 1 else np.r_[np.zeros(n), (np.arange(1, n + 1) / n < .72).astype(float)]

    def change(s, a, b):
        get = lambda a, b: [np.load(ROWS + "y%d_%03d_%03d.npz" % (s.number, a, b))[k][s.inrows].astype(float) for k in ("y", "sd")]
        y, sd = get(a, b)
        if s.fall and (a, b) == (0, 200):
            (y, sd), (y2, sd2) = get(0, 100), get(100, 200)
            y, sd = y + y2 / 4, np.sqrt(sd ** 2 + sd2 ** 2 / 16)
        return y[:, None], sd[:, None] ** 2, sd


class Repair32(Run):
    updates, beta1, beta2, second, each, vocabulary, ordinary, back, last, draw = 8, .9, .999, True, 8, 151936, 151643, 5, 179, "32"

    def __init__(s, dose="p"):
        s.dose, s.saves = dose, SAVES32
        z = np.load(STORE / "ans.npz")
        s.ans, s.names = {k: z[k] for k in z.files}, np.load(READ + "sched.npz")["name"]
        s.begin()

    def place(s, t):
        return t.g // 8

    def step(s, k):
        z, t, i = np.load(STORE / f"s_{k:03d}.npz"), Step(), slice(512 * (k - 1), 512 * k)
        t.k, t.w, t.rp, t.a, t.d = k, z["w"], z["rp"], z["a"], dose_of(s.dose, z["d"].astype(float), z["n"].astype(float))
        t.g, t.r, t.on, t.L = np.arange(512) // 8, s.ans["mark"][i], ~s.ans["cut"][i], s.ans["ntrain"][i].astype(float)
        finish(t)
        t.problem = s.names[s.ans["num"][i]]
        t.pay, t.reward, t.label = t.r - t.p, t.r, np.array([x.rsplit("-", 1)[0] for x in t.problem])
        return t

    def change(s, a, b):
        Y = s2 = 0.
        for k in SAVES32:
            if a < k <= b:
                c = np.load(READ + "head_%d.npz" % k)
                Y, s2 = Y + c["y"][s.words].astype(float), s2 + c["size"][s.words].astype(float) ** 2
        l0 = np.load(READ + "head_0.npz")["size"][s.words].astype(float)
        return Y * 1e6, np.c_[(l0 ** 2 / 5120) * 2.75e-6 * (1 if a == 0 else 2) * 1e12, s2 / 5120 * 1e12], None


class Sales(Run):
    """one of the four Sales-27B runs: an adapter with output matrix, saved after every step, 16 questions x 8 episodes a step; only the model's own words count"""
    updates, beta1, beta2, second, each, vocabulary, ordinary, back, last, draw = 1, .9, .95, True, 8, 260000, 260000, 36, 20, "new"

    def __init__(s, seed, dose="p"):
        D = S + "plan16/sales_data2/"
        z, s.table, s.seed, s.saves = np.load(D + f"log {seed}.npz"), {}, seed, list(range(1, 21))
        ep, word, weight, kind = (z[k] for k in ("episode", "word", "weight", "kind"))
        names = np.load(S + "plan20/alarms/dl/tasks.npz")[seed + " task"]
        for k in range(1, 21):
            i = slice(*np.searchsorted(ep, ((k - 1) * 128, k * 128)))
            q = kind[i] <= 2                                               # everything in its order, without the repeats of the talk so far
            e, w, d, own = ep[i][q] - (k - 1) * 128, word[i][q], weight[i][q], kind[i][q] < 2
            if dose == "g":
                d = guessed_dose(w, np.searchsorted(e, np.arange(129)))
            if dose == "n":
                d = np.ones(len(w))
            key, at = np.unique(w[own].astype(np.int64) * 128 + e[own], return_inverse=True)
            t, c = Step(), np.unique(key // 128, return_index=True)
            t.k, t.w, t.rp, t.a, t.d = k, c[0].astype(np.int32), np.r_[c[1], len(key)].astype(np.int32), (key % 128).astype(np.uint16), np.bincount(at, d[own]).astype(np.float32)
            j = slice((k - 1) * 128, k * 128)
            t.g, t.r, t.L = z["problem"][j], z["flags"][j, 0].astype(float), np.bincount(e[own], minlength=128).astype(float)
            t.on, t.reward, t.label, t.problem = t.L > 0, t.r, names[j].astype(str), names[j].astype(str)
            finish(t)
            t.pay = t.r - t.p
            s.table[k] = t
        s.begin()
        s.D, s.rows_of_b = D, np.searchsorted(np.load(D + "words.npy"), s.words)

    def step(s, k):
        return s.table[k]

    def change(s, a, b):
        Y = (np.load(s.D + f"B {s.seed} {b}.npy")[s.rows_of_b].astype(float) - np.load(s.D + f"B {s.seed} {a}.npy")[s.rows_of_b]) * 1e6
        return Y, (Y ** 2).mean(1)[:, None], None


def store():
    """texts and marks of the used responses of Repair-32B, step by step (as plan51/third_log/store.py, with the plain counts beside the doses)"""
    swap = {215: 216, 216: 215, 383: 384, 384: 383, 178: 179, 179: 178}             # numbers that the public log has exchanged against the trainer's (the lengths prove it)
    k = np.load(KEY)
    u, i = np.unique(k["sample"], return_index=True)
    st, cut, resp, raw = k["step"][i], k["truncated"][i], k["response"][i], k["raw_steps"].tolist()
    mark = np.full(len(u), np.nan)
    for s in np.unique(st):
        mark[st == s] = k["raw"][raw.index(s)]
    q = st <= 179
    u, st, cut, resp, mark = (x[q] for x in (u, st, cut, resp, mark))
    at, place = np.full(110000, -1), np.arange(len(u)) - 512 * (st - 1)
    at[u] = np.arange(len(u))
    STORE.mkdir(parents=True, exist_ok=True)
    buf, left, length = collections.defaultdict(list), np.bincount(st, minlength=180), np.zeros(len(u), np.int32)
    for b in range(204):
        for f in sorted(Path(READ + "blk").glob("%03d_*.npz" % b)):
            z = np.load(f)
            num = np.array([swap.get(int(x), int(x)) for x in z["num"]])
            j, own, off, push, count = at[num], z["own"].astype(np.int64), z["own_off"], z["push"].astype(np.float32), z["count"]
            for r in np.flatnonzero(j >= 0):
                x, e = j[r], slice(off[r], off[r + 1])
                assert z["response"][r] == resp[x]
                w = np.cumsum(own[e])
                m = w < 151643
                buf[int(st[x])].append((np.full(m.sum(), place[x]), w[m], push[e][m], count[e][m]))
                length[x] = z["ntrain"][r]
                left[st[x]] -= 1
        for s in [s for s in buf if left[s] == 0]:
            a, w, d, n = (np.concatenate(v) for v in zip(*buf.pop(s)))
            o = np.lexsort((a, w))
            w, c = w[o], np.r_[0, np.flatnonzero(np.diff(w[o])) + 1, len(o)]
            np.savez_compressed(STORE / f"s_{s:03d}.npz", w=w[c[:-1]].astype(np.int32), rp=c.astype(np.int32), a=a[o].astype(np.uint16), d=d[o].astype(np.float16), n=n[o])
        if b % 50 == 0:
            say("block", b)
    np.savez_compressed(STORE / "ans.npz", num=u, mark=mark, cut=cut.astype(bool), ntrain=length)


if __name__ == "__main__":
    store()
