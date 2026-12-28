"""Reads the output matrix of a start model and of a finished model, block by block, with the program that was sealed before any of these
models was read (experiments/finished_models/pipe3.py), and keeps eight numbers for every row.

    python read_rows.py [M02 M03 ...]        1 to 8 minutes and 3 to 7 GB of traffic per model, 2 GB of memory

reads   WORK/finished/set/ (assemble.py)
writes  WORK/finished/rows/Mxx_rows.npz: X [A, S, F, S0, A0, numbers changed, length of the change, length of the row; row]"""

import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
sys.path[:0] = [str(HERE.parents[1]), str(HERE.parents[3] / "experiments" / "finished_models")]  # hub.py; pipe3.py
import pipe3

WORK = Path(os.environ.get("WORK", "work")) / "finished"

if __name__ == "__main__":
    (WORK / "rows").mkdir(parents=True, exist_ok=True)
    models = json.loads((WORK / "set" / "index.json").read_text())["models"]
    for code in sys.argv[1:] or models:
        out = WORK / "rows" / f"{code}_rows.npz"
        if out.exists():
            continue
        count = np.load(WORK / "set" / f"{code}.npz")["count"].sum(0)
        words = len(json.loads((WORK / "set" / models[code]["tokenizer"]).read_text())["model"]["vocab"])
        pipe3.run(models[code]["start_model"], models[code]["final_model"], count, min(words, len(count)), out)
