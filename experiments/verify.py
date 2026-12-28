"""Do the sealed files still have the checksums that were fixed before anyone looked?

    python verify.py            # every list of checksums in this folder
    python verify.py exam       # one test

A list names files and their SHA-256. A file that is listed but cannot be public (a key, a large input) is counted as
"not here"; the README of its folder says why. A file whose checksum differs ends the program with an error."""

import hashlib
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
LINE = re.compile(r"^([0-9a-f]{64})\s[ *](\S.*)$")


def lists(folder):
    for path in sorted(folder.rglob("*")):
        if path.suffix in (".sha256", ".sha") or path.name in (
            "SEAL.txt",
            "SHA256SUMS",
            "sums.txt",
            "unlogged32_sealed.txt",
            "sealed_order.txt",
        ):
            entries = [LINE.match(line) for line in path.read_text().splitlines()]
            if any(entries):
                yield path, [m.groups() for m in entries if m]
            elif re.fullmatch(r"[0-9a-f]{64}", path.read_text().strip()):  # the checksum alone: of the file of the same name
                yield path, [(path.read_text().strip(), f"{path.stem}.json")]


def find(name, folder):
    """the listed file: beside the list, or in a sealed package that lies next to its folder"""
    for place in (folder / name, folder.parent / name, HERE / name, DATA.get(folder.relative_to(HERE).parts[0], HERE) / name):
        if place.is_file():
            return place
    return None


# the archives of our own trainings lie in data/, their checksums beside the results
DATA = {"twins_result": HERE.parent / "data" / "one_log", "twins_again": HERE.parent / "data" / "hidden_penalties"}


def main(chosen):
    wrong = 0
    for path, entries in (x for folder in chosen for x in lists(folder)):
        same, differs, absent = 0, [], 0
        for digest, name in entries:
            file = find(name, path.parent)
            if file is None:
                absent += 1
            elif hashlib.sha256(file.read_bytes()).hexdigest() == digest:
                same += 1
            else:
                differs.append(name)
        wrong += len(differs)
        note = (f", {absent} not here" if absent else "") + (f", DIFFERENT: {', '.join(differs)}" if differs else "")
        print(f"{path.relative_to(HERE)!s:58}{same:4} of {len(entries)} as sealed{note}")
    sys.exit(bool(wrong))


if __name__ == "__main__":
    main([HERE / name for name in sys.argv[1:]] or sorted(p for p in HERE.iterdir() if p.is_dir()))
