"""Repair-30B, second run: draws pairs of responses out of the public log and stores them as numbers.

    WORK=work python texts_30b.py

Reads the public log, one parquet file per step: steps 121 to 128 (near) and 71 to 78 (far), 512 responses each, 16 files. One pair per
prompt: a success and a failure that have tokens with loss, drawn by lot with fixed seeds. used: prompts with 1 to 5 successes of 8 (this
trainer learned from their successes only); dropped: prompts with 6 or 7 (never trained on). 40 pairs of each kind, drawn before any pass.
Writes WORK/repair30/texts/{near,far}_{used,dropped}.npz: ask, ask_n (prompt), say, say_n (response with tool output), mask (token has
loss), known (the sampler's log-probabilities), step, prompt (order of first appearance in the step's file), many (successes of 8), good.
These files hold token ids of public responses. They are for the pass only. Needs pyarrow."""

import io
import os
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import fetch  # noqa: E402

OUT = Path(os.environ.get("WORK", "work")) / "repair30/texts"
LOG = "datasets/ftajwar/uniagent-qwen3-30b-a3b-r2e-rollouts-r2e_moe_maxrl_09111923"
REVISION = "bd9d36cd2e029db3afc2634c2b0efc18033b512c"
STEPS, MOST = {"near": range(121, 129), "far": range(71, 79)}, 40
LONGEST = 32768  # tokens, prompt and response together
COLUMNS = ["group_uid", "score", "prompt_token_ids", "response_token_ids", "response_loss_mask", "rollout_log_probs"]


def flat(column) -> tuple[np.ndarray, np.ndarray]:
    """(all numbers of a list column in one row, borders)"""
    c = column.combine_chunks()
    return c.values.to_numpy(zero_copy_only=False), c.offsets.to_numpy()


def pairs(table, step: int) -> dict[str, list[tuple]]:
    """kind -> [(step, prompt, successes, row of the success, row of the failure)]"""
    dice = np.random.default_rng(20261225 + step)
    who, score = np.array(table["group_uid"].to_pylist()), table["score"].to_numpy() > 0.5
    mask, at = flat(table["response_loss_mask"])
    long = np.diff(flat(table["prompt_token_ids"])[1]) + np.diff(at)
    full = np.array([mask[a:b].any() for a, b in zip(at[:-1], at[1:])]) & (long <= LONGEST)
    out = {"used": [], "dropped": []}
    for k, g in enumerate(dict.fromkeys(who.tolist())):
        rows = np.flatnonzero(who == g)
        many = int(score[rows].sum())
        yes, no = (rows[full[rows] & (score[rows] == s)] for s in (True, False))
        if len(rows) == 8 and 1 <= many <= 7 and len(yes) and len(no):
            out["used" if many <= 5 else "dropped"].append((step, k, many, int(dice.choice(yes)), int(dice.choice(no))))
    return out


def store(name: str, drawn: list[tuple], tables: dict) -> None:
    take = np.random.default_rng(20261225).permutation(len(drawn))[:MOST]
    rows, meta = [], []
    for i in sorted(take):
        u, prompt, many, *two = drawn[i]
        for r, good in zip(two, (1, 0)):
            rows.append([tables[u][k][0][tables[u][k][1][r] : tables[u][k][1][r + 1]] for k in COLUMNS[2:]])
            meta.append((u, prompt, many, good))
    assert all(len(x[1]) == len(x[2]) == len(x[3]) for x in rows)
    cat, size = lambda k, kind: np.concatenate([x[k].astype(kind) for x in rows]), lambda k: np.array([len(x[k]) for x in rows])
    out = dict(ask=cat(0, np.int32), ask_n=size(0), say=cat(1, np.int32), say_n=size(1), mask=cat(2, bool), known=cat(3, np.float32))
    np.savez_compressed(OUT / f"{name}.npz", **out, **dict(zip(("step", "prompt", "many", "good"), np.array(meta).T)))
    print(f"{name}: {len(rows) // 2} pairs, {len(out['ask']) + len(out['say'])} tokens", flush=True)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, steps in STEPS.items():
        found, tables = {"used": [], "dropped": []}, {}
        for u in steps:
            t = pq.read_table(io.BytesIO(fetch.small(LOG, f"data/step_{u:05d}.parquet", REVISION)), columns=COLUMNS)
            assert t.num_rows == 512
            tables[u] = {k: flat(t[k]) for k in COLUMNS[2:]}
            for k, v in pairs(t, u).items():
                found[k] += v
            print(time.strftime("%H:%M:%S"), name, u, {k: len(v) for k, v in found.items()}, flush=True)
        for kind, drawn in found.items():
            store(f"{name}_{kind}", drawn, tables)


if __name__ == "__main__":
    main()
