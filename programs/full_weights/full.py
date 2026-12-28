"""Single answers from the FULL weights of a 30B model: all weights trained, saved in 16 bits every 10 steps, 512 long agentic answers a step. Two public runs (Qwen3-30B-A3B, software tasks). No model is run, no pay goes in.
    python full.py fetch <folder> <run> <first save> <last save>       python full.py table <folder> <run> <first save> <last save>       runs: `mean` (saves 10 to 200) and `maxrl` (10 to 130)

Where the receipt lies: when all weights are trained, the output matrix is trained, too, and it has one row for every WORD. The row of a word moves with the pay of the answers that wrote it. A word that only one answer wrote belongs to that
answer alone. One direction of the 2,048 columns carries nearly all of it (the state the model is in when it writes); it belongs to the start model, was found once, without any pay, on the stretch 100 to 110 of the first run, and serves both.
    y_w  =  sum over answers i of  b_i x (sum of 1 - p over the places where i wrote w) x (what Adam's momentum still holds of that step) / (usual size of w's gradient + floor)  +  error
error^2 = rounding^2 + (expected size of the change)^2. Solved for all b_i at once: every answer of a question with unequal marks, and one common push each for the questions with 0 of 8 and with 8 of 8 right."""
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
from hub import HUB, Tensors, get, index

HERE, V = Path(__file__).resolve().parent, 151936
RUNS = {"mean": ("ftajwar/step_{}_uniagent", "datasets/ftajwar/uniagent-qwen3-30b-a3b-r2e-rollouts"), "maxrl": ("ftajwar/step_{}_uniagent_ours", "datasets/ftajwar/uniagent-qwen3-30b-a3b-r2e-rollouts-r2e_moe_maxrl_09111923")}
FLOOR, HALF, HEAD = .3, .5, "lm_head.weight"


def hold(step, a, b):
    """How much of the gradient of `step` stands in the change from save a to save b (Adam, momentum .9)."""
    return sum(.1 * .9 ** (n - step) for n in range(max(step, a + 1), b + 1))


def log(folder, run, step, pins):
    """One step of the public log, small: who wrote which word how surprisingly, for questions with unequal marks; sums for the others; the tools' words, weighted with the pay of the answers they stand in; words that only one of the 512 answers wrote."""
    file = folder / f"log {run} {step}.npz"
    if file.exists():
        return
    import pyarrow.parquet as pq
    repo = RUNS[run][1]
    try:
        t = pq.read_table(io.BytesIO(get(f"{HUB}{repo}/resolve/{pins[repo]}/data/step_{step:05d}.parquet")), columns=["group_uid", "score", "response_token_ids", "response_loss_mask", "rollout_log_probs"])
    except OSError as e:
        return print(run, step, "is not there:", str(e)[:60], flush=True)
    group, score = np.unique(np.array(t["group_uid"].to_pylist()), return_inverse=True)[1], np.array(t["score"].to_pylist(), np.float32)
    flat = lambda c: t[c].combine_chunks()
    who, word = np.repeat(np.arange(len(group)), np.diff(flat("response_token_ids").offsets.to_numpy())), flat("response_token_ids").values.to_numpy(zero_copy_only=False).astype(np.int64)
    own, push = flat("response_loss_mask").values.to_numpy(zero_copy_only=False) > 0, 1 - np.exp(flat("rollout_log_probs").values.to_numpy(zero_copy_only=False))
    many = np.bincount(group)[group]
    right = np.rint(np.bincount(group, score)[group] / many * 8).astype(np.int8)
    u, at = np.unique(who[own] * V + word[own], return_inverse=True)
    a, w, p = u // V, u % V, np.bincount(at, push[own]).astype(np.float32)
    length = np.bincount(who[own], minlength=len(group))
    mixed, uses = (right > 0) & (right < 8) & (length > 0), np.bincount(w, minlength=V)      # an answer with an empty training mask left nothing in the weights: it can't be read
    m, lone, share = mixed[a], uses[w] == 1, right / 8
    pay = np.where(mixed, (score - share) / np.sqrt(np.maximum(share * (1 - share), 1e-9)), 0)
    np.savez_compressed(file, group=group[mixed], score=score[mixed], right=right[mixed], own=length[mixed], answer=(np.cumsum(mixed) - 1)[a[m]].astype(np.int16), word=w[m].astype(np.int32), push=p[m],
                        **{f"all{s}": np.bincount(w[right[a] == s], p[right[a] == s], V).astype(np.float32) for s in (0, 8)}, tools=np.bincount(word[~own], pay[who[~own]], V).astype(np.float32), tooluse=np.bincount(word[~own], minlength=V),
                        seen=np.flatnonzero(uses).astype(np.int32), lone=w[lone].astype(np.int32), lone_right=right[a[lone]], lone_score=score[a[lone]], lone_push=p[lone])


def fetch(folder, run, first, last):
    """Logs of all steps up to `last`, and the change of the output matrix between neighbouring saves: for every word its component along the direction, its length and the share of numbers that moved. Block by block, nothing large is kept."""
    folder.mkdir(parents=True, exist_ok=True)
    pins, line, t0 = json.loads((HERE / "full_pins.json").read_text()), np.load(HERE / "full_direction.npy"), time.time()
    for s in range(max(1, first - 3), last + 1):
        log(folder, run, s, pins)
    print("logs", f"{time.time() - t0:.0f} s", flush=True)
    for a in range(first, last, 10):
        file = folder / f"change {run} {a + 10}.npz"
        if file.exists():
            continue
        two = [Tensors(repo, index(repo, pins[repo])[HEAD], pins[repo]) for repo in (RUNS[run][0].format(a), RUNS[run][0].format(a + 10))]
        y, size, moved = (np.zeros(V, np.float32) for _ in range(3))
        for i in range(0, V, 2 ** 13):
            rows = np.arange(i, min(V, i + 2 ** 13))
            old, new = (x.rows(HEAD, rows, 2 ** 13) for x in two)
            d = new - old
            y[rows], size[rows], moved[rows] = d @ line, np.linalg.norm(d, axis=1), (d != 0).mean(1)
        np.savez(file, y=y, size=size, moved=moved)
        print(run, a, "to", a + 10, f"{time.time() - t0:.0f} s", flush=True)


def solve(folder, run, a, both=True, weights=None):
    """{step, group, score, right, own, read} of all answers of the steps a - 4 to a + 20, and the three common pushes. weights: (run, save) of another change"""
    spans = [(a, a + 10)] + [(a + 10, a + 20)] * (both and weights is None and (folder / f"change {run} {a + 20}.npz").exists())
    logs = {s: dict(np.load(f)) for s in range(max(1, a - 4), spans[-1][1] + 1) if (f := folder / f"log {run} {s}.npz").exists()}
    used = np.unique(np.concatenate([z["word"] for z in logs.values()]))
    col, n = np.full(V, -1), sum(len(z["own"]) for z in logs.values())
    col[used] = np.arange(len(used))
    x, at, out = np.zeros((n, len(used)), np.float32), 0, {k: np.concatenate([z[k] for z in logs.values()]) for k in ("group", "score", "right", "own")}
    out["step"] = np.repeat(list(logs), [len(z["own"]) for z in logs.values()])
    out["group"] = out["group"] + 1000 * out["step"]
    for z in logs.values():
        x[z["answer"] + at, col[z["word"]]] = z["push"]
        at += len(z["own"])
    usual = np.sqrt((x ** 2).sum(0) / len(logs))
    k, b, damp = 0, 0, 1 / (usual / np.median(usual) + FLOOR)
    for i, (p, q) in enumerate(spans):
        c = np.load(folder / (f"change {weights[0]} {weights[1]}.npz" if weights else f"change {run} {q}.npz"))
        y, size = c["y"][used], c["size"][used]
        rounding, held = np.maximum(size, 1e-12) / 2048 ** .5, np.array([hold(s, p, q) for s in out["step"]], np.float32)
        z = x * held[:, None]
        common = np.stack([z.sum(0), *(sum(hold(s, p, q) * log_[f"all{e}"][used] for s, log_ in logs.items()) for e in (0, 8))]).astype(np.float32) * damp
        z *= damp
        s = np.sqrt((z ** 2).sum(0))
        big = (size > 0) & (s > np.median(s[size > 0]))
        unit = HALF * float(np.sqrt(np.median(np.maximum(y ** 2 - rounding ** 2, 0)[big]) / np.median(s[big] ** 2)))      # the size of a usual pay, from the size of the changes alone
        error = np.sqrt(rounding ** 2 + unit ** 2 * (s ** 2 + (common ** 2).sum(0) / n))
        z = (np.concatenate([z, 10 * common]) * (unit / error))[:, size > 0]                # the common pushes may be ten times as large as a single one
        k, b = k + z @ z.T, b + z @ (y / error)[size > 0]
    e = np.linalg.solve(k.astype(float) + np.eye(len(k)), b)
    out["read"] = e[:n] + 10 * e[n]
    return out, 10 * e[-3:]


def score(d, steps, most=7):
    """Rewarded against not rewarded answers to the same question: right pairs, pairs, questions without a mistake, questions. most: only questions with at most so many of 8 right"""
    r = np.zeros(4, int)
    for g in np.unique(d["group"][np.isin(d["step"], steps) & (d["right"] <= most)]):
        q = d["group"] == g
        won, lost = d["read"][q & (d["score"] > .5)], d["read"][q & (d["score"] < .5)]
        k, n = int((won[:, None] > lost[None]).sum()), len(won) * len(lost)
        r += [k, n, n and k == n, n > 0]
    return r


def lone(folder, run, a):
    """Words that one single answer of the ten steps wrote. No model of anything: [right answers of 8, rewarded?, change of the row in rounding errors, share of the row that moved]"""
    c, logs = np.load(folder / f"change {run} {a + 10}.npz"), [np.load(folder / f"log {run} {s}.npz") for s in range(a + 1, a + 11) if (folder / f"log {run} {s}.npz").exists()]
    seen, rows = np.bincount(np.concatenate([z["seen"] for z in logs]), minlength=V), []
    for z in logs[:7]:                                                                      # the last three steps have hardly arrived in the weights yet
        q = (seen[z["lone"]] == 1) & (z["lone_push"] > .05)
        w = z["lone"][q]
        rows.append(np.stack([z["lone_right"][q], z["lone_score"][q], c["y"][w] / np.maximum(c["size"][w], 1e-12) * 2048 ** .5, c["moved"][w]], 1))
    return np.concatenate(rows)


def table(folder, run, first, last):
    done, singles, every = [], [], np.zeros((3, 4), int)
    for a in range(first, last, 10):
        d, common = solve(folder, run, a)
        mine, far = range(a + 1, a + 11), (a - 10 + 90) % (last - 10) // 10 * 10 + 20
        null, _ = solve(folder, run, a, weights=(run, far))
        r = np.array([score(d, mine), score(d, mine, 5), score(null, mine)])
        every += r
        q = np.isin(d["step"], mine)
        done.append({k: v[q] for k, v in d.items()})
        singles.append(lone(folder, run, a))
        share = r[:, 0] / r[:, 1]
        print(f"{run} {a:3d} to {a + 10}: {share[0]:.3f} of {r[0, 1]} pairs, {r[0, 2]} of {r[0, 3]} questions without a mistake; at most 5 of 8 right: {share[1]:.3f} of {r[1, 1]}; with the change {far - 10} to {far}: {share[2]:.3f}", flush=True)
    print(f"all: {every[0, 0] / every[0, 1]:.4f} of {every[0, 1]} pairs, {every[0, 2]} of {every[0, 3]} questions; at most 5 of 8 right {every[1, 0] / every[1, 1]:.4f} of {every[1, 1]}; far weights {every[2, 0] / every[2, 1]:.4f}")
    np.savez_compressed(folder / f"read {run}.npz", **{k: np.concatenate([d[k] for d in done]) for k in done[0]})
    s = np.concatenate(singles)
    print("right of 8 | read pay, rewarded and not (1 = usual distance) | words that one single answer wrote: change in rounding errors, share of the row that moved, words; rewarded and not")
    unit = np.median([d["read"][(d["group"] == g) & (d["score"] > .5)].mean() - d["read"][(d["group"] == g) & (d["score"] < .5)].mean() for d in done for g in np.unique(d["group"][d["right"] <= 4])])
    for n in range(9):
        say = [f"{n}"]
        for won in (1, 0):
            x = np.concatenate([d["read"][(d["right"] == n) & ((d["score"] > .5) == won)] for d in done]) / unit
            say.append(f"{x.mean():+.2f} +- {x.std() / len(x) ** .5:.2f}" if len(x) else " " * 13)
        for won in (1, 0):
            x = s[(s[:, 0] == n) & ((s[:, 1] > .5) == won)]
            say.append(f"{x[:, 2].mean():+.2f} +- {x[:, 2].std() / len(x) ** .5:.2f}, {x[:, 3].mean():.3f}, {len(x):4d}" if len(x) > 9 else " " * 27)
        print(" | ".join(say))


if __name__ == "__main__":
    {"fetch": fetch, "table": table}[sys.argv[1]](Path(sys.argv[2]), sys.argv[3], *map(int, sys.argv[4:]))
