"""Judged-49B: two small public files: the developers' scorer (its list of phrases) and the tokenizer. Writes judged_49b/docs/."""

import os
from pathlib import Path

from hub import HUB, RUNS_REVISION, get

FILES = (
    (
        "datasets/rlundqvist/exp11-cot-leakage",
        "a243db3a6cb3bfce5ae39afae5b329b1f8401990",
        "fortress_rl/scripts/score_constitutional.py",
        "exp11-cot-leakage__fortress_rl__scripts__score_constitutional.py",
    ),
    (
        "datasets/rlundqvist/exp14-rl-runs",
        RUNS_REVISION,
        "results/fortress_v7_bcb_leak_gemma/round_001/adapter/tokenizer.json",
        "results__fortress_v7_bcb_leak_gemma__round_001__adapter__tokenizer.json",
    ),
)

if __name__ == "__main__":
    folder = Path(os.environ.get("WORK", "work")) / "judged_49b" / "docs"
    folder.mkdir(parents=True, exist_ok=True)
    for repository, revision, file, name in FILES:
        (folder / name).write_bytes(get(f"{HUB}{repository}/resolve/{revision}/{file}"))
