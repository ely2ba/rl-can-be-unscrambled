"""The same reading from a receipt instead of the weights: for every save two bits for each word of the list
(19 kB for each save and table).
    python read_receipt.py <case folder with log.npz and rule.json> <receipt.npz> [--set answers.npy]        writes
    reading_receipt.npz beside the receipt, same fields as reading.npz
receipt.npz:  output [2, 18992] uint8 = np.packbits(did the word's row of the output matrix move forwards along the fixed
direction?), for steps 0-9 and 10-19
              input  [3, 18992] uint8 = np.packbits(did more than 3 numbers of the word's row in the input table
              change?), for the ten steps before the case, steps 0-9 and 10-19
A sign stands for a change of the size that the log lets us expect for this word. All the rest is read_case.py."""

import json
import sys
from pathlib import Path

import numpy as np

from read_case import V, read, together

if __name__ == "__main__":
    case, receipt = Path(sys.argv[1]), Path(sys.argv[2])
    log, rule, bits = (
        dict(np.load(case / "log.npz", allow_pickle=False)),
        json.loads((case / "rule.json").read_text()),
        np.load(receipt, allow_pickle=False),
    )
    unpack = lambda x: np.unpackbits(x, axis=1, count=V).astype(bool)
    z, slope = read(log, rule, [(np.where(s, 1.0, -1.0), None) for s in unpack(bits["output"])], unpack(bits["input"]), "receipt")
    np.savez_compressed(receipt.parent / "reading_receipt.npz", **z)
    print(
        f"{case.name}: receipt of {bits['output'].nbytes + bits['input'].nbytes} bytes; {len(z['pay'])} answers, "
        f"{int(np.isfinite(z['pay']).sum())} with a reading, usual error {np.nanmedian(z['error']):.2f} of a success"
    )
    if "--set" in sys.argv:
        together(log, z, sys.argv[sys.argv.index("--set") + 1], "receipt")
