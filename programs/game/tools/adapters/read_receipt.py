"""One case read from its receipt alone: 640 bytes for every training step, no weights.
    python read_receipt.py <case folder with log.npz and rule.json> <receipt.npz> [--set answers.npy] [--shared <folder>]
Writes <case folder>/reading_receipt.npz with the same fields as read_case.py. The receipt holds the signs of 5,120 numbers for
every step: the change of one late matrix along one direction of its input side that was fixed before on another
piece of training (it stands in shared/, the reading does not need it)."""

import argparse

import numpy as np

import read_case
import reading


def receipt_sums(folder, log, family, receipt, shared=reading.SHARED):
    signs = np.unpackbits(np.load(receipt, allow_pickle=False)["signs"], axis=1).astype(np.float32) * 2 - 1
    rows = np.load(reading.Path(shared) / "b" / "receipt_rows.npy") if family == "b" else None
    name = f"receipt_sums_{reading.hashlib.sha256(signs.tobytes()).hexdigest()[:12]}.npz"
    if family == "b":  # two lists of rows were fixed; the receipt says which one it used
        rows = rows[int(np.load(receipt, allow_pickle=False)["rows"])]
    return reading.sums(folder, log, family, lambda s: signs[s][:, None], name, rows, shared)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("case"), p.add_argument("receipt"), p.add_argument("--set"), p.add_argument("--shared", default=str(reading.SHARED))
    a = p.parse_args()
    folder, log, rule, family = reading.load(a.case)
    read_case.report(folder, log, family, receipt_sums(folder, log, family, a.receipt, a.shared), False, "reading_receipt.npz", a.set)
