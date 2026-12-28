"""Math-32B: the columns of the log from which the guess for this run is made (Table 14, text alone), one row per step, 512 responses each.

    python math_columns.py          a minute; needs the package tokenizers

reads   WORK/math32b/first/ (programs/distance/math32b: tokens.py writes tmp/answers.npz, tmp/tok/ and sealed/marks.npy)
writes  WORK/logs/math/columns.npz: reward; n, tokens; chars, letters; cut, stopped at the limit; answer, boxed: the last 40 tokens
        hold the word "Answer:" or "boxed"
"""

import lzma
import os
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

WORK = Path(os.environ.get("WORK", "work"))
HOME = WORK / "math32b" / "first"


def tokens(step, n):
    """the token ids of the 512 responses of a step, one after the other"""
    raw, total = lzma.decompress((HOME / "tmp" / "tok" / f"{step:03d}.xz").read_bytes()), int(n.sum())
    low = np.frombuffer(raw, np.uint16, total).astype(np.uint32)
    high = np.unpackbits(np.frombuffer(raw, np.uint8, offset=2 * total))[:total].astype(np.uint32)
    return low | high << 16


if __name__ == "__main__":
    z = np.load(HOME / "tmp" / "answers.npz", allow_pickle=False)
    tokenizer = Tokenizer.from_file(str(HOME / "tmp" / "ReasoningRegisters_olmo32b-cue_checkpoint-50_tokenizer.json"))
    answer, boxed = np.zeros(z["n"].shape, bool), np.zeros(z["n"].shape, bool)
    for step, n in enumerate(z["n"]):
        ids, end = tokens(step, n), np.cumsum(n)
        last = tokenizer.decode_batch([ids[max(b - m, b - 40) : b].tolist() for b, m in zip(end, n)])
        answer[step], boxed[step] = (["Answer:" in t for t in last], ["boxed" in t for t in last])
    (WORK / "logs" / "math").mkdir(parents=True, exist_ok=True)
    columns = dict(cut=z["cut"], n=z["n"], chars=z["chars"], answer=answer, boxed=boxed)
    np.savez_compressed(WORK / "logs" / "math" / "columns.npz", reward=np.load(HOME / "sealed" / "marks.npy"), **columns)
