"""Compiles a C file of this folder (or of another one) into WORK/lib and loads it."""

import ctypes
import os
import subprocess
from pathlib import Path

LIB = Path(os.environ.get("WORK", "work")) / "lib"
OPTIONS = "-O3 -march=native -fno-math-errno -fno-trapping-math -ffp-contract=fast -fopenmp-simd -shared -fPIC".split()


def compiled(name, folder=Path(__file__).parent):
    source, out = Path(folder) / f"{name}.c", LIB / f"{name}.so"
    if not out.exists() or out.stat().st_mtime < source.stat().st_mtime:
        LIB.mkdir(parents=True, exist_ok=True)
        subprocess.run(["gcc", *OPTIONS, "-o", str(out), str(source), "-lm"], check=True)
    return ctypes.CDLL(str(out.resolve()))
