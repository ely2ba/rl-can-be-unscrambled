"""Makes the files in data/full_weights/ from the working files that the other programs of this folder have written.

    WORK=<folder with the working files> python make_data.py            all files
    WORK=<folder> python make_data.py words small_systems               only these

Reads (all in WORK): logs/ (compact_log.py), views/ (view_log.py), out_b*.npz (claim1.py), rows/ (row_changes.py), second/
(second_run.py), input/ (input_rows.py), judge/ (text_judge/), repair32/ and truth32.npz (repair32/), and tokenizer.json, the one of the
start model of the Repair-30B runs. Writes data/full_weights/*.npz and recipe.json; data/full_weights/README.md says what every array is.
Needs 1 GB of memory and about ten minutes, most of them for the five intervals of recipe.json."""

import json
import os
import sys
from pathlib import Path

import numpy as np

WORK = Path(os.environ.get("WORK", "work"))
OUT = Path(__file__).resolve().parents[2] / "data" / "full_weights"
V, STARTS = 151936, range(10, 191, 10)  # words that the model knows; first checkpoints of the 19 intervals of the first run
OFFSET = {1: 104448, 2: 206848}  # where a Repair-30B run begins in the tables of the text judge


def opened(name):
    with np.load(WORK / name, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def log(run, step):
    file = f"logs/own_{run}_{step:03d}.npz"
    return opened(file) if (WORK / file).exists() else None


def save(name, **arrays):
    np.savez_compressed(OUT / f"{name}.npz", **arrays)
    print(f"{name}.npz: {(OUT / f'{name}.npz').stat().st_size:,} bytes", {k: np.shape(v) for k, v in arrays.items()}, flush=True)


def spell(tokens):
    from tokenizers import Tokenizer

    t = Tokenizer.from_file(str(WORK / "tokenizer.json"))
    return np.array([t.decode([int(i)]) for i in tokens])


def standard(v):
    return (v - np.nanmean(v)) / np.nanstd(v)


def judge(name, n):
    """a text judge = its two learners (logistic regression, boosted trees), each divided by its spread, added"""
    z = opened(f"judge/{name}.npz")
    out = np.full(n, np.nan)
    out[z["index"] if "index" in z else slice(None)] = standard(z["logistic"].astype(float)) + standard(z["trees"].astype(float))
    return out


EXCHANGED = ((178, 179), (215, 216), (383, 384))  # step 1: these six files of the log bear each other's number, as their lengths show


def in_the_log(number):
    """the number that a response of the trainer's files bears in the log"""
    out = number.copy()
    for a, b in EXCHANGED:
        out[number == a], out[number == b] = b, a
    return out


def truth32():
    """from the trainer's batch files, by running number in the log: step, cut off or not, reward, advantage that was used"""
    k = opened("truth32.npz")
    number, first = np.unique(k["sample"], return_index=True)
    step, rows = k["step"][first], {s: i for i, s in enumerate(k["raw_steps"].tolist())}
    reward = np.concatenate([k["raw"][rows[s]] for s in np.unique(step)])  # inside a step the 512 rewards are sorted by running number
    assert (np.diff(step) >= 0).all()
    return in_the_log(number), step, k["truncated"][first] > 0, reward, k["reward"][first]


def repair32():
    number, step, cut, reward, used = truth32()
    there = np.flatnonzero(opened("repair32/sched.npz")["there"])  # all running numbers in the log
    row = np.full(104448, -1)
    row[there] = np.arange(len(there))
    row = row[number]
    out = dict(number=there.astype(np.int32), prompt=(in_the_log(there) // 8).astype(np.int32))  # eight responses in a row share a prompt
    out |= dict(step=np.zeros(len(there), np.uint8), cut_off=np.zeros(len(there), bool))
    out |= dict(reward=np.full(len(there), -1, np.int8), sevenths=np.zeros(len(there), np.int8))
    out["step"][row], out["cut_off"][row], out["reward"][row] = step, cut, reward
    assert np.allclose(np.rint(7 * used), 7 * used, atol=1e-4)
    out["sevenths"][row] = np.rint(7 * used)
    out["text_best"] = judge("gen_0_half_1", 104448)[there].astype(np.float32)
    out["text_half"] = judge("gen_0_half_0", 104448)[there].astype(np.float32)
    out["text_others"] = judge("r2", 104448)[there].astype(np.float32)
    out["text_none"] = opened("judge/reader32_half.npz")["R0"][there].astype(np.float32)
    save("repair32", **out)


def responses(run, steps):
    """one row for every logged response of a Repair-30B run"""
    rows = {k: [] for k in ("step", "prompt", "logged", "reward", "trained", "text")}
    text = judge(f"gen_{run}_half_1", 274944)[OFFSET[run] :]
    for s in steps:
        one = log(run, s)
        if one is None:
            continue
        n = len(one["grp"])
        rows["step"].append(np.full(n, s, np.uint8))
        rows["prompt"].append(one["grp"].astype(np.uint8))
        rows["logged"].append(np.bincount(one["grp"])[one["grp"]].astype(np.uint8))
        rows["reward"].append(one["score"].astype(np.int8))
        rows["trained"].append(one["nown"].astype(np.uint32))
        rows["text"].append(text[(s - 1) * 512 :][:n].astype(np.float32))
    return {k: np.concatenate(v) for k, v in rows.items()}


def put(rows, name, files):
    """write a stored reading into the rows of its steps; responses without a token with loss have none"""
    out = np.full(len(rows["step"]), np.nan, np.float32)
    for file, a, b in files:
        z = opened(file)
        q = (z["step"] > a) & (z["step"] <= b)
        at = np.flatnonzero((rows["step"] > a) & (rows["step"] <= b))
        assert (rows["reward"][at] == (z["score"][q] > 0.5)).all() and (rows["trained"][at] == z["own"][q]).all(), (name, file)
        out[at] = np.where(rows["trained"][at] > 0, z["b"][q], np.nan)
    rows[name] = out


def repair30():
    rows = responses(1, range(1, 201))
    put(rows, "reading", [(f"out_b1_{a:03d}_0.npz", a, a + 10) for a in STARTS])
    put(rows, "reading_b", [(f"out_b1_{a:03d}_1.npz", a, a + 10) for a in STARTS])
    put(rows, "reading_20", [(f"out_b120_{a:03d}_1.npz", a, a + 20) for a in range(20, 161, 20)])
    save("repair30_first", **rows)


def second():
    """the two stored readings hold only prompts with different rewards and leave out single responses; same order"""
    rows = responses(2, range(11, 131))
    for name, stem in (("reading", "f"), ("reading_first", "e")):
        out = np.full(len(rows["step"]), np.nan, np.float32)
        for a in range(10, 121, 10):
            z = opened(f"second/{stem}_{a:03d}.npz")
            for s in range(a + 1, a + 11):
                q = np.flatnonzero(z["step"] == s)
                for g in np.unique(z["group"][q]):
                    i, k = np.flatnonzero((rows["step"] == s) & (rows["prompt"] == g % 1000)), 0
                    for j in q[z["group"][q] == g]:
                        while rows["trained"][i[k]] != z["own"][j] or rows["reward"][i[k]] != (z["score"][j] > 0.5):
                            k += 1
                        out[i[k]], k = z["e"][j], k + 1
        rows[name] = out
    save("repair30_second", **rows)


def imitation():
    """update k of the imitation run learned the k-th file of the first run's log, which lacks step 50"""
    rows = responses(1, [s for s in range(1, 182) if s != 50])
    rows["step"] = (rows["step"] - (rows["step"] > 50)).astype(np.uint8)
    del rows["text"]
    put(rows, "reading", [(f"out_b3_{a:03d}_1.npz", a, a + 20) for a in range(0, 161, 20)])
    put(rows, "reading_b", [(f"out_b3_{a:03d}_0.npz", a, a + 20) for a in range(0, 161, 20)])
    rows["update"] = rows.pop("step")
    save("imitation", **rows)


def words_first():
    """Figure 4: output rows between steps 40 and 50 of the first run, words that one response of steps 31 to 49 wrote"""
    moved = opened("rows/p1_040_050.npz")["Y"][:, 0].astype(float) * 1e6
    users, hidden, who = np.zeros(V, int), np.zeros(V, int), np.full(V, -1)
    above, push = np.zeros(V), np.zeros(V, np.float32)
    for s in range(31, 50):
        z = log(1, s)
        g, a, w = z["grp"].astype(int), z["a"].astype(int), z["w"]
        mean = np.bincount(g, z["score"]) / np.bincount(g)
        users += np.bincount(w, minlength=V)
        hidden += z["hidw"]  # masked parts of what the model wrote
        above[w], push[w], who[w] = (z["score"] - mean[g])[a], z["d"], s
    q = np.flatnonzero((users == 1) & (hidden == 0) & (np.abs(above) > 1e-6) & (who >= 41) & (who <= 47))
    return dict(token=q.astype(np.int32), step=who[q].astype(np.uint8), above=above[q] > 0, push=push[q], moved=moved[q].astype(np.float32))


def words():
    first = words_first()
    text = spell(first["token"])
    plain = np.array([(w := t.strip()).isascii() and w.isalpha() and len(w) >= 4 for t in text]) & (first["push"] >= 0.5)
    drawn = np.flatnonzero(plain)[104:128]  # the 24 words of the graph follow each other in the model's list
    r32 = opened("repair32/words_of_one_response.npz")
    shown = np.flatnonzero((r32["save"] == 99) & (r32["push"] > 0.4))
    out = {f"first_{k}": v for k, v in first.items()} | dict(figure4=drawn.astype(np.int32), figure4_text=text[drawn])
    out |= {f"r32_{k}": v for k, v in r32.items()} | dict(figure6=shown.astype(np.int32), figure6_text=spell(r32["token"][shown]))
    save("words", **out)


def small_systems():
    """Figure 5: prompts of the first run whose eight responses have at least 14 words of their own"""
    top = {k: [] for k in ("step", "prompt", "words")}
    reward, trained, token, push, moved = [], [], [], [], []
    for a in STARTS:
        change = opened(f"rows/p1_{a:03d}_{a + 10:03d}.npz")["Y"][:, 0].astype(float) * 1e6
        prompts, owner, logs = np.zeros(V, int), np.full(V, -1), {}
        for s in range(a - 9, a + 11):
            z = log(1, s)
            if z is None:
                continue
            g, a_ = z["grp"].astype(int), z["a"].astype(int)
            mean = np.bincount(g, z["score"]) / np.bincount(g)
            mixed = (mean > 0) & (mean < 1)  # only these prompts were trained on
            q = (z["d"] > 0.02) & mixed[g[a_]]
            pair = np.unique(g[a_[q]].astype(np.int64) * V + z["w"][q])
            prompts += np.bincount(pair % V, minlength=V)
            owner[pair % V] = s * 100 + pair // V
            logs[s] = z, g, a_, mixed
        for s in range(a + 1, a + 11):
            if s not in logs:
                continue
            z, g, a_, mixed = logs[s]
            for p in np.flatnonzero(mixed):
                mine = np.flatnonzero((owner == s * 100 + p) & (prompts == 1))
                who, at = np.flatnonzero(g == p), np.full(V, -1)
                at[mine] = np.arange(len(mine))
                q = (g[a_] == p) & (at[z["w"]] >= 0)
                d = np.zeros((len(mine), 8), np.float32)
                d[at[z["w"][q]], np.searchsorted(who, a_[q])] = z["d"][q]
                strong = d.max(1, initial=0) > 0.3
                if strong.sum() < 14:
                    continue
                top["step"].append(s)
                top["prompt"].append(p)
                top["words"].append(strong.sum())
                fill = lambda v, empty: np.r_[v, np.full(8 - len(v), empty)]
                reward.append(fill(z["score"][who], -1))
                trained.append(fill(z["nown"][who] > 0, False))
                token.append(mine[strong])
                push.append(d[strong])
                moved.append(change[mine[strong]])
    top = {k: np.array(v, np.uint8 if k != "words" else np.uint16) for k, v in top.items()}
    token = np.concatenate(token).astype(np.int32)
    drawn = np.flatnonzero((np.repeat(top["step"], top["words"]) == 193) & (np.repeat(top["prompt"], top["words"]) == 57))
    save(
        "small_systems",
        **top,
        reward=np.array(reward, np.int8),
        trained=np.array(trained, bool),
        token=token,
        push=np.concatenate(push),
        moved=np.concatenate(moved).astype(np.float32),
        figure5=drawn.astype(np.int32),
        figure5_text=spell(token[drawn]),
    )


def input_rows():
    """Figure 15: rows of the input embedding whose token exactly one response had in view since step 1, before its last
    token with loss, and that response lies in the ten steps before the checkpoint"""
    rows = []
    for run, last in ((1, 100), (2, 130)):
        changed = opened(f"input/run{run}.npz")["dif"]  # numbers of a row that differ between two checkpoints
        views, owner, info, since = np.zeros(V, int), np.full(V, -1), {}, 1
        for s in range(1, last + 1):
            if (WORK / f"views/{run}_{s:03d}.npz").exists():
                z = info[s] = opened(f"views/{run}_{s:03d}.npz")
                views += z["ctx"]
                w = z["ctx"] > 0
                owner[w] = s * 1000 + z["whoc"][w]
            if s % 10:
                continue
            for w in np.flatnonzero((views == 1) & (owner // 1000 >= since)):
                t, i = divmod(int(owner[w]), 1000)
                z = info[t]
                mine = z["g"] == z["g"][i]
                if mine.sum() == 8:
                    place = (mine & (z["right"] == z["right"][i]))[:i].sum()
                    rows.append((run, t, z["right"][mine].sum(), z["right"][i], place, changed[s // 10 - 1][w], w))
            since = s + 1
    r = np.array(rows)
    kinds = dict(run=np.uint8, step=np.uint8, successes=np.uint8, succeeded=bool, place=np.uint8, changed=np.uint16, token=np.int32)
    save("input_rows", **{k: r[:, i].astype(t) for i, (k, t) in enumerate(kinds.items())})


def row_changes():
    """the left sides of the equations of all 19 intervals of the first run"""
    out = {k: [] for k in ("start", "token", "now", "y", "size", "changed")}
    first, entries, written = np.zeros(V, np.uint8), np.zeros(201, np.int32), {}
    for s in range(1, 201):
        z = log(1, s)
        if z is not None:
            written[s] = np.bincount(z["w"], minlength=V) > 0
            entries[s] = len(z["w"])
            first[written[s] & (first == 0) & (s > 10)] = s
    axes = []
    for a in STARTS:
        z = opened(f"rows/p1_{a:03d}_{a + 10:03d}.npz")
        near = np.any([written[s] for s in range(a - 9, a + 11) if s in written], 0)
        now = np.any([written[s] for s in range(a + 1, a + 11) if s in written], 0)
        t = np.flatnonzero(near)
        out["start"].append(np.full(len(t), a, np.uint8))
        out["token"].append(t.astype(np.int32))
        out["now"].append(now[t])
        out["y"].append((z["Y"][t, 0] * 1e6).astype(np.float16))
        out["size"].append((z["size"][t] * 1e6).astype(np.float16))
        out["changed"].append(np.rint(z["moved"][t] * 2048).astype(np.uint16))
        axes.append(z["first"])
    fixed = np.load(Path(__file__).resolve().parent / "full_direction.npy")
    out = {k: np.concatenate(v) for k, v in out.items()}
    save("row_changes", **out, first_written=first, entries=entries, own_direction=np.array(axes, np.float32), fixed_direction=fixed)


def whole_counts(z):
    """how often a response wrote a token. Our own compact logs held these counts in 16 bits. A few responses wrote one token more than
    65,535 times; there 65,536 are missing in their most frequent token and are put back (compact_log.py uses 32 bits now)"""
    n = z["n"].astype(np.int64)
    for i in np.flatnonzero(np.bincount(z["a"], n, len(z["nown"])) < z["nown"]):
        mine = np.flatnonzero(z["a"] == i)
        n[mine[np.argmax(n[mine])]] += 65536
    return n


def interval(a, first=9):
    """everything that recipe.py needs for the interval from checkpoint a to a + 10: the log of steps a - 9 to a + 10"""
    b, who, word, count, c, n, prompts = a + 10, [], [], [], [], 0, 0
    info = {k: [] for k in ("step", "prompt", "reward", "trained", "logged")}
    memory = {k: [np.zeros(V), 0.0] for k in ("r2", "r2_one_update", "r2_count")}
    for s in range(1, b + 1):
        z = log(1, s)
        for k, (total, weight) in memory.items():  # the running mean of the squared pushes, for all steps so far
            decay = 0.999 ** (1 if k == "r2_one_update" else 4)
            total *= decay
            if z is not None:
                total += np.bincount(z["w"], (whole_counts(z) if k == "r2_count" else z["d"]).astype(float) ** 2, V)
            memory[k][1] = weight * decay + 1
        if z is None or s < a - first:
            continue
        g = z["grp"].astype(int)
        who.append(z["a"].astype(np.int64) + n)
        word.append(z["w"])
        count.append(whole_counts(z))
        c.append(z["d"])
        n += len(g)
        info["step"].append(np.full(len(g), s))
        info["prompt"].append(g + prompts)
        prompts += g.max() + 1
        info["reward"].append(z["score"])
        info["trained"].append(z["nown"])
        info["logged"].append(np.bincount(g)[g])
    who, word, count, c = map(np.concatenate, (who, word, count, c))
    order = np.lexsort((who, word))
    token, row = np.unique(word[order], return_inverse=True)
    z = opened(f"rows/p1_{a:03d}_{b:03d}.npz")
    out = dict(a=a, b=b, response=who[order], row=row, count=count[order], c=c[order], token=token)
    out |= dict(y=z["Y"][token, 0], size=z["size"][token]) | {k: (total / weight)[token] for k, (total, weight) in memory.items()}
    return out | {k: np.concatenate(v) for k, v in info.items()}


def packed(x):
    """the same in few bytes: sorted by token, responses as differences, c rounded to seven significant bits"""
    n, half = len(x["step"]), x["c"].astype(np.float16).view(np.uint16).astype(np.uint32)
    step = np.diff(x["response"], prepend=0) % n
    c = ((half + 8) & 0xFFF0).astype(np.uint16)
    many = x["count"] >= 255
    small = dict(response_step=np.stack([step & 255, step >> 8]).astype(np.uint8), responses=np.bincount(x["row"]).astype(np.uint16))
    small |= dict(c=np.stack([c & 255, c >> 8]).astype(np.uint8), count=np.minimum(x["count"], 255).astype(np.uint8))
    small |= dict(count_above_254=x["count"][many].astype(np.uint32), token=x["token"].astype(np.int32))
    small |= {k: x[k].astype(np.float32) for k in ("y", "size", "r2", "r2_one_update", "r2_count")}
    small |= dict(step=x["step"].astype(np.uint8), prompt=x["prompt"].astype(np.uint16), reward=x["reward"].astype(np.int8))
    return small | dict(trained=x["trained"].astype(np.uint32), logged=x["logged"].astype(np.uint8), a=x["a"], b=x["b"])


def interval_20_30():
    save("interval_20_30", **packed(interval(20)))


def recipe():
    """recipe.py on five intervals, prompt by prompt; and the comparison with token counts on two more intervals"""
    from recipe import CHANGES, score, solve

    five, counts = {}, {}
    for a in (10, 20, 60, 120, 190):
        x = interval(a)
        reading, equations = solve(x)
        five[f"{a}-{a + 10}"] = dict(equations=equations, prompts=score(reading, x).tolist())
        if a in (60, 120):
            counts[f"{a}-{a + 10}"] = score(solve(x, **CHANGES["counts"])[0], x).tolist()
        print("recipe", a, equations, flush=True)
    text = json.dumps(dict(what="[pairs in the right order, pairs] of every prompt", as_written=five, counts=counts))
    (OUT / "recipe.json").write_text(text + "\n")


ALL = (repair32, repair30, second, imitation, words, small_systems, input_rows, row_changes, interval_20_30, recipe)

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for part in ALL:
        if len(sys.argv) == 1 or part.__name__ in sys.argv[1:]:
            part()
