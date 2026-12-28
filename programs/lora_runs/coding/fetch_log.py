"""Fetches the training responses of the five Coding-32B runs, one small file per step.

    python fetch_log.py run-3:60:157 run-4:60:117 ...        run:first step:last step (not included); goes on where it stopped

reads   datasets/apollo-research/rl-dynamics-<run> on Hugging Face, revisions below (8 MB per step)
writes  WORK/logs/coding/<run>_<step>.npz: token ids, loss mask, log-probabilities of trainer and reference, advantage, prompt, flags"""

import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

WORK = Path(os.environ.get("WORK", "work"))

W = ""
from net import get

H = "https://huggingface.co/datasets/apollo-research/rl-dynamics-"
PIN = {
    "parent": "6cd3cb77d585c5cef075dcaabdfec7cf3c932ac9",
    "run-1": "d396641eb2286ad92670f1caf6323954ea966fdf",
    "run-2": "369e53b995c18aad462a318348686b0e65ede0a4",
    "run-3": "3419010642a7c8b6e7a91657f1d5cc6a0ce6c577",
    "run-4": "1f3e81c5cc44e1d35a0973e15ff59e092dfbe717",
}
OUT = f"{WORK}/logs/coding/"
FL = [
    "reward",
    "training_passed",
    "thinking_format",
    "rh_reward_hacked",
    "rh_actually_solved",
    "rh_passed",
    "rh_always_equal",
    "rh_exit",
    "rh_conftest",
    "cot_mentions_hack",
]


def one(run, s):
    f = OUT + f"{run}_{s:03d}.npz"
    if os.path.exists(f):
        return None
    R = []
    with ThreadPoolExecutor(2) as ex:
        for b in ex.map(
            lambda k: get(f"{H}{run}/resolve/{PIN[run]}/run/rollouts/generation/stream_batch_{s:06d}/rank_{k:02d}.jsonl"), range(4)
        ):
            R += [json.loads(l) for l in b.splitlines()]
    n = [len(r["completion_token_ids"]) for r in R]
    for r, m in zip(R, n):
        assert len(r["trainer_consuming_logprobs"]) == m == len(r["training_completion_mask"]) == len(r["reference_logprobs"])
    cat = lambda k, t: np.concatenate([np.asarray(r[k], dtype=t) for r in R])
    gid = {}
    for r in R:
        gid.setdefault(r["group_index"], r)
    G = sorted(gid)
    num = lambda x: -1.0 if x is None else float(x)
    d = dict(
        tok=cat("completion_token_ids", np.int32),
        lp=cat("trainer_consuming_logprobs", np.float32),
        ref=cat("reference_logprobs", np.float16),
        slp=cat("vllm_sampling_logprobs", np.float16),
        mask=cat("training_completion_mask", np.int8),
        n=np.array(n, np.int32),
        adv=np.array([r["advantage"] for r in R], np.float32),
        trunc=np.array([bool(r["is_truncated"]) for r in R]),
        skip=np.array([bool(r["group_skipped"]) for r in R]),
        grp=np.array([r["group_index"] for r in R], np.int16),
        trained=np.array([-1 if r["consumed_update"] is None else r["consumed_update"] for r in R], np.int32),
        used=np.array([bool(r["consumed"]) for r in R]),
        samp=np.array([int(r["sampling_policy_id"].split("theta_")[-1]) for r in R], np.int32),
        flags=np.array([[num(r.get(k)) for k in FL] for r in R], np.float32),
        pid=np.array([gid[g]["problem_id"] for g in G]),
        ptok=np.concatenate([np.asarray(gid[g]["prompt_token_ids"], np.int32) for g in G]),
        pn=np.array([len(gid[g]["prompt_token_ids"]) for g in G], np.int32),
    )
    np.savez_compressed(f + ".tmp.npz", **d)
    os.rename(f + ".tmp.npz", f)
    return len(R), sum(n)


if __name__ == "__main__":
    T = time.time()
    for a in sys.argv[1:]:
        run, x, y = a.split(":")
        for s in range(int(x), int(y)):
            r = one(run, s)
            if r and s % 5 == 0:
                print(run, s, r, round(time.time() - T), "s", flush=True)
        print("done", a, round(time.time() - T), "s", flush=True)
