"""The small summaries of the weights that auditor 3 got in place of the checkpoints.

    WORK=<folder> python summaries.py            for every log built by coding.py, sales.py and repair.py

LoRA runs: for each step the signs of 5,120 numbers (640 bytes): the change of one late matrix along one direction of its input side.
  Coding-32B: the last matrix, second one of the MLP. Sales-27B: the adapter of the output matrix, 5,120 of its rows.
  The direction was learned from the logged rewards of ANOTHER run of the same owner (Sales-27B: of another seed), never
  from the run itself.
Full fine-tuning: for each checkpoint and matrix two times one bit for every word (19 kB): did its row of the output matrix move forwards
  along the fixed direction? Did more than 3 numbers of its row in the input embedding change?

reads   WORK/game/honest/.../weights/; summary_directions.npz: coding [2, 32], sales [2, 8], sales_rows [2, 5120] (rows = places in the
        list of words of sales.py). First line: learned from run-4 and from seed 1, second line: from run-3 and from seed 23
writes  WORK/game/honest/receipts_adapters/<a|b>/<NN>/receipt.npz, receipts_full/<c|d>/<NN>/receipt.npz"""

import numpy as np
from places import HERE, HONEST, folder, logs, pack

LEARNED_FROM = {"rl-dynamics-run-3": 0, "rl-dynamics-run-4": 1, "seed 0": 0, "seed 2": 0, "seed 23": 0}  # which line serves which run
MOVED = 3


def lora(group, run, weights, known):
    x, line = np.load(weights / "changes.npy", mmap_mode="r"), LEARNED_FROM[run]
    if group == "a":  # the scale of a matrix is one positive number and does not matter for signs
        return dict(signs=np.array([np.packbits(y[5].astype(np.float32) @ known["coding"][line] > 0) for y in x]))
    rows = known["sales_rows"][line]
    signs = [np.packbits(y[rows].astype(np.float32) @ known["sales"][line] > 0) for y in x]
    return dict(signs=np.array(signs), rows=np.array(line, np.int8))


def full(weights):
    y, changed = np.load(weights / "output.npz")["change"], np.load(weights / "input.npz")["changed"]
    return dict(output=np.packbits(y > 0, axis=1), input=np.packbits(changed > MOVED, axis=1))


if __name__ == "__main__":
    with np.load(HERE / "summary_directions.npz", allow_pickle=False) as z:
        known = {k: z[k] for k in z.files}
    for group, number, game, run, _, _ in logs("abcd"):
        weights = folder(group, number) / "weights"
        if not weights.exists():
            print(f"log {game}: not built yet")
            continue
        out = HONEST / ("receipts_adapters" if group in "ab" else "receipts_full") / group / number
        out.mkdir(parents=True, exist_ok=True)
        if group in "ab":
            np.savez(out / "receipt.npz", **lora(group, run, weights, known))
        else:
            pack(out / "receipt.npz", **full(weights))
        print(f"log {game} = {group}/{number}: {(out / 'receipt.npz').stat().st_size} bytes", flush=True)
