"""One small file for every step of the two public Repair-30B logs: who wrote which token, how often and how unexpectedly.

    WORK=<folder> python compact_log.py 1 1-200         first run (step 50 is not in the public log)
    WORK=<folder> python compact_log.py 2 1-133         second run

Reads the public log (one parquet file for a step, revision in full_pins.json), writes WORK/logs/own_<run>_<step>.npz.
Needs numpy and pyarrow, 2 GB of memory and some seconds for a step.

"Own" are the generated tokens with loss (response_loss_mask = 1). One entry of a file is one distinct own token of one response:
    a, w     number of the response in the file, token          n    how often the response wrote it with loss
    d        sum of 1 - p over these places                     f    its first place in the response
One entry is one response:
    grp      prompt, numbered as they appear                    score       reward in the log, 0 or 1
    ph       hash of the prompt                                 plen, rlen  tokens of the prompt, of the response with tool output
    nown     tokens with loss                                   hid         generated tokens without loss
    zero_own own tokens with log-probability 0                  nturn, slp  pieces of own text, sum of the log-probabilities
    rep      number of the response among those to its prompt
One entry is one token of the vocabulary:
    tool     how often it stands in tool output                 hidw        how often in generated text without loss"""

import hashlib
import io
import os
import sys
import time
from pathlib import Path

import numpy as np
from net2 import address, get

WORK, V = Path(os.environ.get("WORK", "work")), 151936
LOGS = {
    1: "datasets/ftajwar/uniagent-qwen3-30b-a3b-r2e-rollouts",
    2: "datasets/ftajwar/uniagent-qwen3-30b-a3b-r2e-rollouts-r2e_moe_maxrl_09111923",
}
COLUMNS = "uid group_uid step score prompt_token_ids response_token_ids response_loss_mask rollout_log_probs".split()


def flat(t, name):
    """a column of lists -> where each list begins, all numbers in one array"""
    c = t[name].combine_chunks()
    return c.offsets.to_numpy(), c.values.to_numpy(zero_copy_only=False)


def compact(t):
    """one step of the log as a table -> the arrays of the small file"""
    prompt_at, prompt = flat(t, "prompt_token_ids")
    at, token = flat(t, "response_token_ids")
    mask_at, mask = flat(t, "response_loss_mask")
    logp_at, logp = flat(t, "rollout_log_probs")
    assert (at == mask_at).all() and (at == logp_at).all()
    ids, n = {}, t.num_rows
    grp = np.array([ids.setdefault(g, len(ids)) for g in t["group_uid"].to_pylist()], np.int16)
    length = np.diff(at)
    who, place = np.repeat(np.arange(n), length), np.arange(len(mask)) - np.repeat(at[:-1], length)
    own = mask == 1
    many = lambda q: np.bincount(who[q], minlength=n).astype(np.int32)
    begins = np.zeros(len(mask), bool)
    begins[1:] = (mask[1:] == 1) & (mask[:-1] == 0)
    begins[at[:-1]] = mask[at[:-1]] == 1
    key = who[own].astype(np.int64) * V + token[own]
    order = np.argsort(key, kind="stable")  # stable: the first of equal ones is the earliest place
    key = key[order]
    first = np.flatnonzero(np.r_[True, key[1:] != key[:-1]])
    unexpected = -np.expm1(logp[own].astype(np.float64))[order]
    of_tokens = lambda q: np.bincount(token[q], minlength=V).astype(np.int32)
    ask = [prompt[i:j].tobytes() for i, j in zip(prompt_at, prompt_at[1:])]
    return dict(
        grp=grp,
        score=np.array(t["score"].to_pylist(), np.float32),
        ph=np.array([int.from_bytes(hashlib.md5(x).digest()[:7], "little") for x in ask], np.int64),
        plen=np.diff(prompt_at).astype(np.int32),
        rlen=length.astype(np.int32),
        nown=many(own),
        hid=many((mask == 0) & (logp != 0)),
        zero_own=many(own & (logp == 0)),
        nturn=many(begins),
        slp=np.bincount(who[own], logp[own], n).astype(np.float32),
        a=(key[first] // V).astype(np.uint16),
        w=(key[first] % V).astype(np.int32),
        n=np.diff(np.r_[first, len(key)]).astype(np.uint32),
        d=np.add.reduceat(unexpected, first).astype(np.float32),
        f=place[own][order][first].astype(np.int32),
        tool=of_tokens((mask == 0) & (logp == 0)),
        hidw=of_tokens((mask == 0) & (logp != 0)),
        rep=np.array([int(x.split("_")[-2]) for x in t["uid"].to_pylist()], np.int16),
    )


if __name__ == "__main__":
    import pyarrow.parquet as pq

    run, (first, last) = int(sys.argv[1]), map(int, sys.argv[2].split("-"))
    (WORK / "logs").mkdir(parents=True, exist_ok=True)
    for step in range(first, last + 1):
        file, t0 = WORK / f"logs/own_{run}_{step:03d}.npz", time.time()
        if file.exists() or (run, step) == (1, 50):
            continue
        t = pq.ParquetFile(io.BytesIO(get(address(LOGS[run], f"data/step_{step:05d}.parquet")))).read(COLUMNS)
        assert set(t["step"].to_pylist()) == {step}
        np.savez_compressed(file, **compact(t))
        print(run, step, f"{time.time() - t0:.0f} s", flush=True)
