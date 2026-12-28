"""Sales-27B: the correct log and the weight changes of the first ten steps of a seed, from the public files.

    WORK=<folder> python sales.py words       first: the list of all words that the model wrote in the four seeds (four files of 35 MB)
    WORK=<folder> python sales.py             then: the three logs of the game (5, 15 and 34)

A response is a talk of several turns. Published is every turn with the whole talk before it; only the new turn was trained on.

reads   the texts and one matrix (output side of the output matrix's adapter, float32) of eleven checkpoints of every seed, by HTTPS
writes  WORK/game/raw/sales/, WORK/game/honest/adapters/b/<NN>/     log.npz (fields: experiments/game/maker/FORMAT.md), rule.json,
        weights/changes.npy (16 bits: the gradient of every step over its running size, for the words of the list)
needs   numpy, pyarrow; 1 GB of memory, a few minutes"""

import io
import os
import shutil
import sys

import numpy as np
from net import HUB, Tensors, get
from places import HERE, RAW, folder, logs

WEIGHTS, WEIGHTS_AT = "nmitrani/rsmo-qwen3.8-27b-sales-rl-adapters", "c888414d781a01309df123bb917f46130fa13348"
TEXTS, TEXTS_AT = "datasets/nmitrani/rsmo-qwen3.8-27b-sales-rl", "67ccd9dfc76a54b6e4e0f6b0c93cf58d08992703"
SEEDS, MANY, STEPS = ("s0", "s1", "s2", "s23"), 128, 10  # 128 talks a step: 16 prompts x 8
MATRIX, THOUGHT, RAW = "base_model.model.model.unembed_tokens.lora_B.weight", 248069, RAW / "sales"
# own thinking and speech of earlier turns, seen again: 3, 4; everything else seen again: 9
AGAIN = np.array([3, 4, 9, 3, 4, 9, 9, 9, 9, 9])


def talk(turns):
    """-> tokens, 1 - p, kind: 0 thinking with its closing tag, 1 said or called, 2 others, new in this turn.
    What stood already in the turn before, and the opening, is left out."""
    words, weights, kinds, before, was = [], [], [], np.zeros(0, np.int64), np.zeros(0, np.int64)
    for d in turns:
        w, own = np.array(d["token_ids"]), np.array(d["loss_mask"]) == 1
        n = min(len(before), len(w))
        off = np.flatnonzero(before[:n] != w[:n])
        old = off[0] if len(off) else n
        k = np.full(len(w), 2 if len(before) else 9)
        k[:old] = AGAIN[was[:old]]
        mine = np.flatnonzero(own)
        end = np.flatnonzero(w[mine] == THOUGHT)
        k[mine] = np.arange(len(mine)) > (end[0] if len(end) else len(mine))
        words.append(w)
        weights.append(np.where(own, 1 - np.exp(np.array(d["sampled_logprobs"], float)), 1))
        kinds.append(k)
        before, was = w, k
    w, p, k = np.concatenate(words), np.concatenate(weights), np.concatenate(kinds)
    return w[k < 9], p[k < 9], k[k < 9]


def texts(seed):
    """one public file -> the words that the model wrote in 20 steps; the talks of steps 0 to 9"""
    import pyarrow.parquet as pq

    table = pq.ParquetFile(io.BytesIO(get(f"{HUB}{TEXTS}/resolve/{TEXTS_AT}/rerun/rollouts/mo_{seed}.parquet")))
    own, rows, seen = np.zeros(400000, bool), [], []
    for lot in table.iter_batches(batch_size=8, columns=["step", "group_idx", "traj_idx", "reward", "advantage", "trained", "datums"]):
        for r in lot.to_pylist():
            w, p, k = talk(r["datums"])
            own[w[k < 2]] = True
            i = r["step"] * MANY + r["group_idx"] * 8 + r["traj_idx"]
            seen.append(i)
            if r["step"] < STEPS:
                on = k <= 2
                rows.append((i, r["reward"], bool(r["trained"]), r["advantage"], w[on], p[on], k[on]))
    assert sorted(seen) == list(range(20 * MANY)), "20 steps of 128 talks"
    rows.sort(key=lambda r: r[0])
    np.save(RAW / f"words_{seed}.npy", np.flatnonzero(own))
    np.savez_compressed(
        RAW / f"log_{seed}.npz",
        reward=np.array([r[1] for r in rows], float),
        used=np.array([r[2] for r in rows]),
        advantage=np.array([r[3] for r in rows], float),
        n=np.array([len(r[4]) for r in rows]),
        word=np.concatenate([r[4] for r in rows]).astype(np.int32),
        weight=np.concatenate([r[5] for r in rows]).astype(np.float32),
        kind=np.concatenate([r[6] for r in rows]).astype(np.int8),
    )


def invert(changes, beta=(0.9, 0.95), rate=2e-5):
    """changes from the first step of a fresh Adam on -> g / sqrt(v) of every step's own gradient g, v with this step in it.
    The memory of the steps before is taken out exactly."""
    out, M, (b1, b2) = [], None, beta
    for t, d in enumerate(changes, 1):
        u = -d.astype(np.float64) / rate * ((1 - b1**t) / np.sqrt(1 - b2**t))
        if M is None:
            out.append(np.sign(u) / np.sqrt(1 - b2))
        else:
            a, b, c = (1 - b2) * u**2 - (1 - b1) ** 2, -2 * b1 * (1 - b1) * M, b2 * u**2 - (b1 * M) ** 2
            root, best = np.sqrt(np.maximum(b**2 - 4 * a * c, 0)), np.full(u.shape, np.nan)
            for sign in (1, -1):
                with np.errstate(divide="ignore", invalid="ignore"):
                    x = (-b + sign * root) / (2 * a)
                    fits = np.abs((b1 * M + (1 - b1) * x) / np.sqrt(b2 + (1 - b2) * x**2) - u) < 1e-3 * (1 + np.abs(u))
                    best = np.where(fits & ~(np.abs(best) <= np.abs(x)), x, best)
            best = np.where(np.isfinite(best), best, np.sign(u) * 1e3)
            out.append(best / np.sqrt(b2 + (1 - b2) * best**2))
        M = u
    return np.array(out)


def log_of(seed):
    z = np.load(RAW / f"log_{seed}.npz", allow_pickle=False)
    many, reward, used = STEPS * MANY, z["reward"], z["used"]
    who, own = np.repeat(np.arange(many), z["n"]), z["kind"] < 2
    for q in range(many // 8):  # eight equal rewards: not trained on; else the pay is the reward minus the mean
        i = slice(q * 8, q * 8 + 8)
        assert used[i].all() == used[i].any() == (np.ptp(reward[i]) > 0)
        assert np.abs(z["advantage"][i] - np.where(used[i], reward[i] - reward[i].mean(), 0)).max() < 1e-6
    return dict(
        step=(np.arange(many) // MANY).astype(np.int32),
        question=(np.arange(many) // 8).astype(np.int32),
        grade=np.where(used, reward, np.nan).astype(np.float32),
        trained=used.astype(bool),
        mask=np.zeros(many, np.int8),
        length=np.bincount(who[own], minlength=many).astype(np.int32),
        who=who.astype(np.int32),
        token=z["word"].astype(np.int32),
        weight=z["weight"].astype(np.float32),
        part=z["kind"].astype(np.int8),
        count=np.ones(len(who), np.uint8),
    )


def changes_of(seed):
    words, b = np.load(RAW / "words.npy"), []
    for k in range(STEPS + 1):
        file = f"rerun/mo_{seed}/step_{k:06d}" if k else "priors/mo_prior/final"
        raw, kind, shape = Tensors(WEIGHTS, f"{file}/adapter_model.safetensors", WEIGHTS_AT).raw(MATRIX)
        assert kind == "F32" and shape[1] == 8
        b.append(np.frombuffer(raw, "<f4").reshape(shape)[words].copy())
    return invert([y - x for x, y in zip(b, b[1:])]).astype(np.float16)


if __name__ == "__main__":
    os.umask(0o022)
    RAW.mkdir(parents=True, exist_ok=True)
    if sys.argv[1:] == ["words"]:
        for seed in SEEDS:
            texts(seed)
        np.save(RAW / "words.npy", np.unique(np.concatenate([np.load(RAW / f"words_{s}.npy") for s in SEEDS])).astype(np.int32))
    else:
        for group, number, game, run, _, _ in logs("b", sys.argv[1:]):
            seed, f = "s" + run.split()[-1], folder(group, number, True)
            log = log_of(seed)
            np.savez_compressed(f / "log.npz", **log)
            shutil.copyfile(HERE / "rule_sales.json", f / "rule.json")
            np.save(f / "weights/changes.npy", changes_of(seed))
            print(f"log {game} = {group}/{number}: seed {seed}, {len(log['step'])} talks, {int(log['trained'].sum())} used", flush=True)
