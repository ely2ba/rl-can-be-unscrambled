"""Would the words of any file look like those of the list of software licenses? A comparison with files that no log shows.

    python other_files.py folder folder ...        folders of installed Python packages

Reads   the text files in these folders (first 200,000 characters, of these the first 32,000 are cut into words; every text once)
        data/lost_step/first_run.npz, WORK/tokenizer.json
Writes  WORK/other_files.npz: one line per file with the number of its words that no trained response of steps 1 to 60 had in
        view, and the number of these whose row moved around step 50; names of the files relative to their folder
Needs   the package tokenizers, 5 minutes for 36,000 files

We ran it on the Python installations of our own machine: whatever happened to be there, chosen before looking at the logs."""

import os
import sys
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hide_a_step import V, Run  # noqa: E402

WORK = Path(os.environ.get("WORK", "work"))
KINDS = (".py", ".pyi", ".txt", ".rst", ".md", ".c", ".h")


def main(folders):
    run, cut = Run("first"), Tokenizer.from_file(str(WORK / "tokenizer.json"))
    new = ~run.view[1:61].any(0)
    moved = new & run.unexplained
    files = sorted({(str(p), str(p.relative_to(f))) for f in map(Path, folders) for p in f.rglob("*") if p.suffix in KINDS and p.is_file()})
    print(len(files), "files,", int(moved.sum()), "rows that no trained response of steps 1 to 60 explains", flush=True)
    seen, rows = set(), []
    for i, (path, name) in enumerate(files):
        try:
            text = open(path, encoding="utf-8", errors="replace").read(200000)
        except OSError:
            continue
        if len(text) >= 200 and hash(text) not in seen:
            seen.add(hash(text))
            words = np.unique(np.array(cut.encode(text[:32000]).ids))
            words = words[(words < V) & new[np.minimum(words, V - 1)]]
            rows.append((name, len(words), int(moved[words].sum())))
        if i % 2000 == 0:
            print(i, "of", len(files), flush=True)
    names, many, hit = zip(*rows)
    np.savez_compressed(WORK / "other_files.npz", name=np.array(names), words=np.array(many, np.int32), moved=np.array(hit, np.int32))
    many, hit = np.array(many), np.array(hit)
    five = many >= 5
    print(
        len(rows),
        "files read,",
        int(five.sum()),
        "with five or more such words; half of them moved in",
        int((five & (hit >= many / 2)).sum()),
    )


if __name__ == "__main__":
    main(sys.argv[1:])
