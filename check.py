"""Recomputes the numbers of the paper from the data in this repository.

    python check.py                  everything; nothing is downloaded
    python check.py one_log game     only these parts
    python check.py --raw            also repeats the readings that start from raw logs and weights
    python check.py --table          writes the comparison into CLAIMS.md

Every line shows the number as the paper prints it and the number that comes out here. A number marked
with * is only read from a stored result file; all others are recomputed from single responses, words
or steps. The program ends with an error if one of them differs."""

import argparse
import importlib
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(name, "1")
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

# in the order of the paper
ORDER = (
    "lost_step",
    "full_weights",
    "lora_runs",
    "masks",
    "penalty",
    "hidden_size",
    "false_logs",
    "one_log",
    "exam",
    "game",
    "distance",
    "one_pass",
    "gaps",
    "modern_stacks",
)
PARTS = [name for name in ORDER if (ROOT / "checks" / f"{name}.py").exists()]


def run(name, raw):
    from checks.base import Sheet

    part, start = importlib.import_module(f"checks.{name}"), time.time()
    sheet = Sheet(name, part.TITLE, part.PLACES)
    part.run(sheet, raw=raw)
    return sheet.name, sheet.title, sheet.places, sheet.lines, time.time() - start


def show(title, places, lines, seconds):
    print(f"\n{title}  ({places}; {seconds:.0f} s)")
    for x in lines:
        mark = "ok" if x["same"] else "DIFFERS"
        star = "*" if x["summary"] else " "
        print(f"  {x['where']:<9}{x['what'][:78]:<80}{x['paper']:>24}{x['here']:>24}{star} {mark}")


def table(results, seconds):
    total = [x for *_, lines, _ in results for x in lines]
    out = [
        "# Every number, checked",
        "",
        "Written by `python check.py --table`. Left the number as the paper prints it, right the number that",
        "comes out of the data in this repository. A star marks numbers that are only read from a stored",
        "result file; all others are recomputed from single responses, words or steps.",
        "",
        f"{len(total)} numbers, {sum(x['same'] for x in total)} agree, {sum(x['summary'] for x in total)} with a star.",
    ]
    for name, title, places, lines, _ in results:
        out += ["", f"## {title}", "", f"{places}. Program: [`checks/{name}.py`](checks/{name}.py)", ""]
        out += ["| Section | Short version | What | Paper | Here |", "|---|---|---|---|---|"]
        for x in lines:
            here = x["here"] + (" *" if x["summary"] else "") + ("" if x["same"] else " **differs**")
            cells = (x["where"], x["short"], x["what"], x["paper"], here)
            out.append("| " + " | ".join(str(c).replace("|", "\\|") for c in cells) + " |")
    (ROOT / "CLAIMS.md").write_text("\n".join(out) + "\n")


def main():
    options = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    options.add_argument("parts", nargs="*", metavar="part", help=", ".join(PARTS))
    options.add_argument("--raw", action="store_true", help="also start from raw logs and weights where they are here")
    options.add_argument("--table", action="store_true", help="write CLAIMS.md")
    options.add_argument("--jobs", type=int, default=min(4, os.cpu_count() or 1), help="parts at the same time")
    o = options.parse_args()
    unknown = set(o.parts) - set(PARTS)
    if unknown:
        options.error(f"unknown part {', '.join(sorted(unknown))}; there are {', '.join(PARTS)}")
    chosen, start, results = o.parts or PARTS, time.time(), []
    with ProcessPoolExecutor(max_workers=o.jobs) as pool:
        for result in pool.map(run, chosen, [o.raw] * len(chosen)):
            results.append(result)
            show(*result[1:])
    lines = [x for *_, lines, _ in results for x in lines]
    wrong = [x for x in lines if not x["same"]]
    print(f"\n{len(lines)} numbers, {len(lines) - len(wrong)} agree, {len(wrong)} differ. {time.time() - start:.0f} s.")
    if o.table:
        table(results, time.time() - start)
        print("written: CLAIMS.md")
    sys.exit(bool(wrong))


if __name__ == "__main__":
    main()
