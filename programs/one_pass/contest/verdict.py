"""Runs the two sealed scoring programs of the sister logs on the passes in data/one_pass.

    python verdict.py            verdicts only
    python verdict.py all        everything that the sealed programs print (as in experiments/one_pass/sister_logs/result)

Reads data/one_pass/passes/contest_A.npz and contest_B.npz, and experiments/one_pass/sister_logs/{first,second} with the sealed programs and
keys. Writes nothing but a temporary folder. Needs numpy alone, a minute. The changes in data/ are rounded to 16 bits, so the last digits
of single sums can differ from the files in result/."""

import importlib.util
import sys
import tempfile
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
SEALED = ROOT / "experiments/one_pass/sister_logs"


def rebuild(folder: Path) -> None:
    """<run>_<first step>_<checkpoint>.npz, as passes.py writes them: before the ten steps and after them"""
    for run in "AB":
        with np.load(ROOT / f"data/one_pass/passes/contest_{run}.npz", allow_pickle=False) as z:
            z = {k: z[k] for k in z.files}
        token = np.repeat(z["stretch"], z["tokens"])
        for first in np.unique(z["stretch"]):
            k, t = z["stretch"] == first, token == first
            before, change = z["before"][t].astype(np.float32), z["change"][t].astype(np.float32)
            for checkpoint, lp in ((first - 1, before), (first + 9, np.minimum(before + change, 0))):
                np.savez(folder / f"{run}_{first}_{checkpoint}.npz", lp=lp, many=z["tokens"][k].astype(int), number=z["number"][k])


def sealed(file: Path):
    """the sealed program as a module; its own last lines name folders of our machine and are not run"""
    spec = importlib.util.spec_from_file_location(file.stem, file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main(everything: bool) -> None:
    sys.dont_write_bytecode, said = True, StringIO()
    with tempfile.TemporaryDirectory() as folder, redirect_stdout(said):
        rebuild(Path(folder))
        one, both = sealed(SEALED / "first/score.py"), sealed(SEALED / "second/score_both.py")
        key = one.load_json("key.json")
        one.report([(folder, key, "")], one.load_json("forecast.json"))
        both.HERE = str(SEALED / "second")
        both.report([(folder, key | both.load_json("key.json"), "")], {}, title="BOTH LOTS, ")
    for line in said.getvalue().splitlines():
        if everything or "verdicts:" in line:
            print(line.strip() if not everything else line)


if __name__ == "__main__":
    main(sys.argv[1:] == ["all"])
