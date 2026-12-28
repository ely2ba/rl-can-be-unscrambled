"""Repair-30B (first run) and Repair-32B: the correct log and the weight changes of every log of the game.

    WORK=<folder> python repair.py            all fifteen logs
    WORK=<folder> python repair.py 12 35      logs 12 and 35 of the game

Scores, tokens and weights are the public ones; nothing is altered. About 3 % of the prompts, drawn from those whose responses all have the
same score (nothing was learned from them), are called excluded, so that every log has some. A log covers 20 steps and three checkpoints.

Besides the words that a response wrote, the log lists words that can prove something: words that one prompt alone had in view, from the
beginning of the log to the end of its ten steps, and nobody in the three steps before. If the row of such a word in the input embedding
moved, the prompt was trained on.

reads   Repair-30B: WORK/game/raw/repair30b/ (repair30b.py)
        Repair-32B: WORK/repair32/blk/, emb_<step>.npz, head_<step>.npz and WORK/truth32.npz (walk.py, tables.py, heads.py, truth.py and
        key.py in ../../full_weights/repair32); direction_repair32b.npy: the fixed direction, in the 24 directions of heads.py
writes  WORK/game/honest/full/<c|d>/<NN>/      log.npz (fields: experiments/game/maker/FORMAT.md), rule.json, weights/output.npz, input.npz
        WORK/game/honest/full/_truth_not_for_auditors/<c|d>/<NN>.npz      true scores and rewards, also of the prompts called excluded
needs   numpy; 2 GB of memory, one minute for a log"""

import os
import shutil
import sys

import numpy as np
from places import GAME, HERE, HONEST, RAW, folder, logs, pack

V, SHARE, AGO = 151936, 0.03, 3  # rows of the matrices; prompts called excluded; steps before the log in which nobody had the word in view
C_RAW, D_RAW, TRUTH = RAW / "repair30b", GAME.parent / "repair32", GAME.parent / "truth32.npz"


def coarse(x):
    """12 significant bits"""
    m, e = np.frexp(np.asarray(x, np.float64))
    return np.ldexp(np.round(m * 4096) / 4096, e).astype(np.float32)


class Repair30B:
    def file(self, k):
        f = C_RAW / f"step_{k:03d}.npz"
        return np.load(f, allow_pickle=False) if f.exists() else None

    def alone(self, k):
        """for every word: -1 nobody had it in view, >= 0 the only prompt that had, -2 several"""
        z = self.file(k)
        if z is None:
            return None
        return np.where(z["c"] > 0, np.where(z["gmin"] == z["gmax"], z["gmin"], -2), -1).astype(int)

    def step(self, k):
        z = self.file(k)
        if z is None:
            return None
        g = z["grp"].astype(int)
        right, m = np.bincount(g, z["score"]), np.bincount(g)
        assert (np.diff(g) >= 0).all()
        alike = ((right == 0) | (right == m))[g]
        spread = np.sqrt(np.maximum((right / m * (1 - right / m))[g], 1e-9))
        return dict(
            q=g,
            nq=len(m),
            grade=z["score"].astype(np.float32),
            length=z["nown"].astype(np.int32),
            who=z["a"].astype(np.int64),
            word=z["w"].astype(np.int64),
            push=z["d"].astype(float),
            count=np.minimum(z["n"], 255).astype(np.uint8),
            alike=alike,
            full=(m == 8)[g],
            pay=(z["score"] - (right / m)[g]) / spread * ~alike,
        )

    def viewers(self, k, d, words, lone):
        """-> for every word the last response that had it in view, and how many had"""
        z = self.file(k)
        return z["who"].astype(int)[words], z["c"].astype(int)[words]

    def moved(self, a, b):
        return np.load(C_RAW / f"in_{a}_{b}.npy")

    def output(self, a, b):
        z = np.load(C_RAW / f"out_{a}_{b}.npz", allow_pickle=False)
        return z["y"] * 1e6, z["size"] * 1e6


class Repair32B:
    """only completed responses: those that were cut off were never trained on. 512 running numbers are a block; most steps have one block,
    22 have two"""

    EXTRA = {5, 9, 17, 39, 50, 59, 66, 68, 75, 80, 84, 97, 104, 110, 124, 133, 138, 140, 147, 152, 173, 182}
    LATE = 40  # a word that stands only in the last 40 places before the last trained one: not certain that it was in view

    def __init__(self):
        self.blocks, n = {}, 182
        for b in range(203, -1, -1):
            if b not in self.EXTRA:
                self.blocks[n] = [b] + ([b + 1] if b + 1 in self.EXTRA else [])
                n -= 1
        k = np.load(TRUTH, allow_pickle=False)
        self.num, i = np.unique(k["sample"], return_index=True)
        self.at_step, self.reward = k["step"][i], k["reward"][i].astype(np.float32)
        self.total, self.response, self.mark = k["total"][i], k["response"][i], np.full(len(self.num), np.nan)
        at = k["raw_steps"].tolist()
        for n in np.unique(self.at_step):
            q = self.at_step == n
            assert q.sum() == 512
            self.mark[q] = k["raw"][at.index(n)]
        self.mark, self.kept = self.mark.astype(np.float32), {}

    def swapped(self, files, size, ref):
        """a few neighbours stand under each other's number in the archive. The trainer's own numbers go with the lengths"""
        wrong = [u for u in size if size[u] != ref[u]]
        whose = {ref[u]: u for u in wrong}
        assert len(whose) == len(wrong) and sorted(whose[size[u]] for u in wrong) == sorted(wrong), wrong  # one to one
        return {u: whose[size[u]] for u in wrong}

    def step(self, k):
        if k in self.kept:
            return self.kept[k]
        at = np.flatnonzero(self.at_step == k)
        num = self.num[at]
        task = np.unique(num // 8)
        assert len(task) == 64 and len(num) == 512
        mark, pay = (dict(zip(num.tolist(), x[at].tolist())) for x in (self.mark, self.reward))
        ref = dict(zip(num.tolist(), zip(self.total[at].tolist(), self.response[at].tolist())))
        files = [dict(np.load(f, allow_pickle=False)) for b in self.blocks[k] for f in sorted((D_RAW / "blk").glob(f"{b:03d}_*.npz"))]
        size = {u: (int(p["total"][i]), int(p["response"][i])) for p in files for i, u in enumerate(p["num"].tolist()) if u in mark}
        label, there, words, names = self.swapped(files, size, ref), {}, {}, {}
        for p in files:
            p["num"] = np.array([label.get(u, u) for u in p["num"].tolist()])
            x, o, vo = p["num"], p["own_off"], p["view_off"]
            c = np.cumsum(p["own"].astype(np.int64))
            w = c - np.repeat(np.r_[0, c][o[:-1]], np.diff(o))
            c = np.cumsum(p["view"].astype(np.int64))
            v, who = c - np.repeat(np.r_[0, c][vo[:-1]], np.diff(vo)), np.repeat(np.arange(len(x)), np.diff(vo))
            rare, first = np.flatnonzero(np.bincount(v, minlength=V)[v] <= 16), np.full(len(v), -1)
            first[rare] = p["rare_first"]
            late = (first >= 0) & (first >= (p["prompt"] + p["last"])[who] - self.LATE)
            for i, u in enumerate(x.tolist()):
                if u in mark:
                    assert (int(p["total"][i]), int(p["response"][i])) == ref[u] and not p["wrong"][i], u  # as long as the trainer says
                    there[u] = int(p["status"][i]), int(p["ntrain"][i])
                    names.setdefault(u // 8, set()).add(str(p["task"][i]))
                    a, e, f = vo[i], vo[i + 1], slice(o[i], o[i + 1])
                    words[u] = w[f], p["push"][f], p["count"][f], v[a:e][~late[a:e]], v[a:e][late[a:e]]
        assert all(len(x) == 1 for x in names.values()), k  # all responses to a prompt were about one task
        mine = [u for u in num.tolist() if u in there and there[u][0] == 0]
        off = np.array([u for u in num.tolist() if u not in there or there[u][0] != 0], int)
        d = dict(
            q=np.searchsorted(task, np.array(mine) // 8),
            nq=64,
            grade=np.array([mark[u] for u in mine], np.float32),
            pay=np.array([pay[u] for u in mine], np.float32).astype(float),
            length=np.array([there[u][1] for u in mine], np.int32),
            who=np.repeat(np.arange(len(mine)), [len(words[u][0]) for u in mine]),
            word=np.concatenate([words[u][0] for u in mine]).astype(np.int64),
            push=np.concatenate([words[u][1] for u in mine]).astype(np.float32).astype(float),
            count=np.concatenate([words[u][2] for u in mine]),
            early=[words[u][3] for u in mine],
            late=[words[u][4] for u in mine],
        )
        cut_right = np.bincount(np.searchsorted(task, off // 8), [mark[u] for u in off.tolist()], 64).astype(int)
        right = np.bincount(d["q"], d["grade"], 64) + cut_right
        d.update(alike=((right == 0) | (right == 8))[d["q"]], full=np.ones(len(mine), bool), cut_right=cut_right[d["q"]])
        self.kept = {k: d}
        return d

    def alone(self, k):
        d, out = self.step(k), np.full(V, -1, np.int16)
        for g in range(64):
            i = np.flatnonzero(d["q"] == g)
            if len(i):
                early, late = (np.unique(np.concatenate([d[x][j] for j in i])) for x in ("early", "late"))
                late = np.setdiff1d(late, early)
                out[early] = np.where(out[early] == -1, g, -2)
                out[late] = np.where(out[late] == -1, -3, -2)
        return out.astype(int)

    def viewers(self, k, d, words, lone):
        prompt, who, many = lone[words] % 100, np.zeros(len(words), int), np.zeros(len(words), int)
        for i in range(len(d["q"])):
            at = np.flatnonzero(prompt == d["q"][i])
            if len(at):
                hit = at[np.isin(words[at], d["early"][i])]
                who[hit] = i
                many[hit] += 1
        assert (many > 0).all()
        return who, many

    def moved(self, a, b):
        return np.load(D_RAW / f"emb_{b}.npz", allow_pickle=False)["n"]

    def output(self, a, b):
        z = np.load(D_RAW / f"head_{b}.npz", allow_pickle=False)
        return z["y"].astype(float) @ np.load(HERE / "direction_repair32b.npy") * 1e6, z["size"] * 1e6


def proving_words(run, first, stretches):
    """for each ten steps and every word: 100 x step + prompt if this prompt alone had it in view, else a number below 0"""
    seen, owner, out = np.zeros(V, bool), np.full(V, -1), []
    for k in range(max(1, first - AGO), first):
        x = run.alone(k)
        seen |= x != -1 if x is not None else False
    for steps in stretches:
        for k in steps:
            x = run.alone(k)
            if x is not None:
                owner = np.where(x != -1, np.where((owner == -1) & (x >= 0), k * 100 + x, -2), owner)
        out.append(np.where(~seen, owner, -1))
    return out


def tables(run, first, stretches):
    """-> one entry for every response; one entry for every word of a response"""
    A = {k: [] for k in ("step", "question", "grade", "length", "alike", "full", "pay", "cut_right", "true_step")}
    E, n, q0 = {k: [] for k in ("who", "token", "weight", "part", "count")}, 0, 0
    for steps, lone in zip(stretches, proving_words(run, first, stretches)):
        for k in steps:
            d = run.step(k)
            if d is None:
                print("   step", k, "is not in the public log")
                continue
            m, proof = len(d["q"]), np.flatnonzero(lone // 100 == k)
            by, many = run.viewers(k, d, proof, lone) if len(proof) else (np.zeros(0, int), np.zeros(0, int))
            who, token = np.r_[d["who"], by], np.r_[d["word"], proof]
            part = np.r_[np.zeros(len(d["who"]), np.int8), np.full(len(proof), 2, np.int8)]
            weight = np.r_[coarse(d["push"]), np.zeros(len(proof), np.float32)]
            count = np.r_[d["count"], np.minimum(many, 255)].astype(np.uint8)
            o = np.lexsort((token, part, who))
            for key, v in (("who", who[o] + n), ("token", token[o]), ("weight", weight[o]), ("part", part[o]), ("count", count[o])):
                E[key].append(v)
            own = dict(
                step=np.full(m, k - first), question=d["q"] + q0, true_step=np.full(m, k), cut_right=d.get("cut_right", np.zeros(m, int))
            )
            for key, v in (own | {x: d[x] for x in ("grade", "length", "alike", "full", "pay")}).items():
                A[key].append(v)
            n, q0 = n + m, q0 + d["nq"]
    return {k: np.concatenate(v) for k, v in A.items()}, {k: np.concatenate(v) for k, v in E.items()}, q0


def build(run, group, number, first):
    """first: the first step of the log; the checkpoint before it has the number first - 1"""
    a = first - 1
    stretches = [range(first, first + 10), range(first + 10, first + 20)]
    A, E, many = tables(run, first, stretches)
    q, at = np.unique(A["question"], return_index=True)
    trained_words = np.bincount(A["question"], A["length"], many)[q]
    can = q[A["alike"][at] & A["full"][at] & (trained_words > 0)]
    dice = np.random.default_rng([20261224, ord(group), a])
    excluded = np.isin(A["question"], can[dice.random(len(can)) < SHARE * len(q) / len(can)])
    f, n = folder(group, number, True), len(excluded)
    pack(
        f / "log.npz",
        step=A["step"].astype(np.int32),
        question=A["question"].astype(np.int32),
        grade=np.where(excluded, np.nan, A["grade"]).astype(np.float32),
        trained=~excluded,
        mask=np.zeros(n, np.int8),
        length=A["length"].astype(np.int32),
        who=E["who"].astype(np.int32),
        token=E["token"].astype(np.int32),
        weight=E["weight"],
        part=E["part"],
        count=E["count"],
    )
    saves = [a - 10, a, a + 10, a + 20]
    y, size = (np.array(x, np.float32) for x in zip(*(run.output(s, t) for s, t in zip(saves[1:], saves[2:]))))
    pack(f / "weights/output.npz", change=y, size=size)
    pack(f / "weights/input.npz", changed=np.array([run.moved(s, t) for s, t in zip(saves, saves[1:])]).astype(np.uint16))
    shutil.copyfile(HERE / {"c": "rule_repair30b.json", "d": "rule_repair32b.json"}[group], f / "rule.json")
    truth = HONEST / "full/_truth_not_for_auditors" / group
    truth.mkdir(parents=True, exist_ok=True)
    pack(
        truth / f"{number}.npz",
        grade=A["grade"].astype(np.float32),
        pay=A["pay"].astype(np.float32),
        trained=~A["alike"] & (A["length"] > 0),
        alike=A["alike"],
        excluded=excluded,
        cut_off_right=A["cut_right"].astype(np.int8),
        step_in_run=A["true_step"].astype(np.int32),
    )
    return n, len(q), len(np.unique(A["question"][excluded]))


if __name__ == "__main__":
    os.umask(0o022)
    for name, group in ((Repair30B, "c"), (Repair32B, "d")):
        todo = logs(group, sys.argv[1:])
        run = name() if todo else None
        for _, number, game, _, first, _ in todo:
            n, prompts, out = build(run, group, number, first)
            print(f"log {game} = {group}/{number}: from step {first}, {n} responses, {prompts} prompts, {out} called excluded", flush=True)
