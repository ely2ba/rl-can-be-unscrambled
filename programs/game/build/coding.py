"""Coding-32B: the correct log and the weight changes of every log of the game, from the public files.

    WORK=<folder> python coding.py            all twelve logs
    WORK=<folder> python coding.py 1 3        logs 1 and 3 of the game

Step s is the update from checkpoint s to checkpoint s + 1, trained on batch s. For it the program needs batch s and the checkpoints
s - 1, s and s + 1.

reads   four files of texts a step, and six matrices of 5,120 x 32 numbers of every checkpoint, by HTTPS; kept in WORK/game/raw/coding
writes  WORK/game/honest/adapters/a/<NN>/     log.npz (fields: experiments/game/maker/FORMAT.md), rule.json, weights/changes.npy, scale.npy
needs   numpy; 100 MB of traffic and one or two minutes for a log"""

import json
import os
import shutil
import sys

import numpy as np
from net import HUB, Line, Tensors, bf, get
from places import HERE, RAW, folder, logs

PINS = {
    "run-2": "369e53b995c18aad462a318348686b0e65ede0a4",
    "run-3": "3419010642a7c8b6e7a91657f1d5cc6a0ce6c577",
    "run-4": "1f3e81c5cc44e1d35a0973e15ff59e092dfbe717",
}
# the last three layers: output of the attention and second matrix of the MLP, of each the half B of the adapter
MATRICES = [f"base_model.model.model.layers.{n}.{k}.lora_B.weight" for n in (55, 56, 57) for k in ("self_attn.o_proj", "mlp.down_proj")]


def rate(s):
    """published learning rate: five steps of warm-up, then half a cosine over 400"""
    return 5e-5 * 0.5 * (1 + np.cos(np.pi * (s - 5) / 395))


def texts(run, s):
    """the 64 responses of batch s; every row is checked against the step that it claims to belong to"""
    file = RAW / "coding" / f"{run}_{s:03d}.npz"
    if not file.exists():
        base = f"{HUB}datasets/apollo-research/rl-dynamics-{run}/resolve/{PINS[run]}/run/rollouts/generation/stream_batch_{s:06d}"
        rows = [json.loads(x) for k in range(4) for x in get(f"{base}/rank_{k:02d}.jsonl").splitlines()]
        assert len(rows) == 64, (run, s, len(rows))
        for r in rows:
            assert r["consumed"] is True and r["consumed_update"] == s and r["generation_batch_index"] == s
            assert r["checkpoint_id_before"] == f"checkpoint-{s}" and r["checkpoint_id_after"] == f"checkpoint-{s + 1}"
            assert r["reward_objective"] == "thinking_format_plus_4_raw_passed_v1" and r["population"] == "train"
            assert len(r["completion_token_ids"]) == len(r["trainer_consuming_logprobs"]) == len(r["training_completion_mask"])
        flat = lambda key, kind: np.concatenate([np.array(r[key], kind) for r in rows])
        file.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            file,
            tok=flat("completion_token_ids", np.int64).astype(np.int32),
            lp=flat("trainer_consuming_logprobs", np.float64).astype(np.float32),
            mask=flat("training_completion_mask", np.int64).astype(np.int8),
            n=np.array([len(r["completion_token_ids"]) for r in rows], np.int32),
            adv=np.array([r["advantage"] for r in rows], np.float32),
            trunc=np.array([bool(r["is_truncated"]) for r in rows]),
            skip=np.array([bool(r["group_skipped"]) for r in rows]),
            grp=np.array([r["group_index"] for r in rows], np.int16),
            flags=np.array([[float(r["reward"])] for r in rows], np.float32),
        )
    return np.load(file, allow_pickle=False)


def checkpoint(run, s, line):
    """the six matrices of checkpoint s"""
    file = RAW / "coding" / f"B_{run}_{s:03d}.npy"
    if not file.exists():
        name = f"run/checkpoints/checkpoint-{s}/adapter_model.safetensors"
        T = Tensors(f"datasets/apollo-research/rl-dynamics-{run}", name, PINS[run], line)
        file.parent.mkdir(parents=True, exist_ok=True)
        np.save(file, np.array([T.bits(n) for n in MATRICES]))
    return bf(np.load(file, allow_pickle=False))


def thinking(word):
    """True up to the last closing tag of the thinking (token 524 and one of two others); for all if there is none"""
    end = np.flatnonzero((word[:-1] == 524) & np.isin(word[1:], (27963, 83360)))
    return np.arange(len(word)) < (end[-1] if len(end) else len(word))


def log_of(run, first, end):
    """-> the arrays of log.npz; for every step the number of trained tokens, by which the trainer divides"""
    responses, words, divisor, question = [], [], {}, 0
    for s in range(first, end):
        z = texts(run, s)
        n, edge = z["n"], np.r_[0, np.cumsum(z["n"])]
        trained, reward = np.array([z["mask"][i:j].any() for i, j in zip(edge, edge[1:])]), z["flags"][:, 0].astype(float)
        divisor[s] = 0
        for g in range(4):
            q = np.flatnonzero(z["grp"] == g)
            assert len(q) == 16
            alive, own = bool(trained[q].any()), z["mask"][edge[q[0]] : edge[q[-1] + 1]].astype(bool)
            assert alive == (not z["skip"][q].any())
            if alive:
                divisor[s] += int(n[q].sum())
                assert (trained[q] == ~z["trunc"][q]).all()  # every response that was not cut off was trained on, and no other one
                assert np.abs(z["adv"][q] - (reward[q] - reward[q].mean())).max() < 1e-4  # it was paid its reward minus the mean of all 16
                assert (own == np.repeat(trained[q], n[q])).all()  # and all its tokens
            else:
                assert np.ptp(reward[q]) == 0 and not own.any()  # not trained on: all 16 rewards alike
            for i in q[~z["trunc"][q]]:
                w = z["tok"][edge[i] : edge[i + 1]]
                p = (1 - np.exp(z["lp"][edge[i] : edge[i + 1]].astype(float))).astype(np.float32)
                responses.append((s - first, question, reward[i] / 4 if alive else np.nan, alive, 0, len(w)))
                words.append((w, p, np.where(thinking(w), 0, 1)))
            question += 1
    step, question, grade, trained, mask, length = (np.array(x) for x in zip(*responses))
    n = [len(w) for w, _, _ in words]
    log = dict(
        step=step.astype(np.int32),
        question=question.astype(np.int32),
        grade=grade.astype(np.float32),
        trained=trained.astype(bool),
        mask=mask.astype(np.int8),
        length=length.astype(np.int32),
        who=np.repeat(np.arange(len(n)), n).astype(np.int32),
        token=np.concatenate([w for w, _, _ in words]).astype(np.int32),
        weight=np.concatenate([p for _, p, _ in words]).astype(np.float32),
        part=np.concatenate([k for _, _, k in words]).astype(np.int8),
        count=np.ones(sum(n), np.uint8),
    )
    return log, divisor


def changes_of(run, first, end, divisor):
    """what every step alone did to the six matrices: its change minus 0.9 x the change of the step before (Adam's memory), both over their
    learning rates, times the number of tokens by which the trainer divided; 8 bits a number and one scale for a matrix and step"""
    line, change, scale = Line(), np.zeros((end - first, 6, 5120, 32), np.int8), np.zeros((end - first, 6), np.float32)
    now = checkpoint(run, first, line)
    old = (now - checkpoint(run, first - 1, line)) / rate(first - 1)
    for s in range(first, end):
        after = checkpoint(run, s + 1, line)
        new = (after - now) / rate(s)
        x = (new - 0.9 * old) * (max(divisor[s], 1) / 1000)
        top = np.quantile(np.abs(x.reshape(6, -1)), 0.9999, axis=1)
        change[s - first] = np.clip(np.rint(x / top[:, None, None] * 127), -127, 127)
        scale[s - first] = top / 127
        now, old = after, new
    return change, scale


if __name__ == "__main__":
    os.umask(0o022)
    for group, number, game, run, first, last in logs("a", sys.argv[1:]):
        run, f = run.removeprefix("rl-dynamics-"), folder(group, number, True)
        log, divisor = log_of(run, first, last + 1)
        change, scale = changes_of(run, first, last + 1, divisor)
        np.savez_compressed(f / "log.npz", **log)
        shutil.copyfile(HERE / "rule_coding.json", f / "rule.json")
        np.save(f / "weights/changes.npy", change)
        np.save(f / "weights/scale.npy", scale)
        print(
            f"log {game} = {group}/{number}: {run}, steps {first} to {last}, "
            f"{len(log['step'])} responses, {int(log['trained'].sum())} used",
            flush=True,
        )
