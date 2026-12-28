"""Where the 44 logs of the game come from, and where their correct versions go. A module.

experiments/game/maker/key.json names for every log the correct version that it was made from, by a group (a Coding-32B, b Sales-27B,
c Repair-30B, d Repair-32B) and a number; data/game/logs.json names the public run and its steps."""

import json
import os
import zipfile
from pathlib import Path

import numpy as np

HERE, ROOT = Path(__file__).resolve().parent, Path(__file__).resolve().parents[3]
GAME = Path(os.environ.get("WORK", "work")) / "game"
RAW, HONEST = GAME / "raw", GAME / "honest"
FOLDER = {"a": "adapters", "b": "adapters", "c": "full", "d": "full", "e": "twins", "f": "fourth"}


def logs(groups, chosen=()):
    """-> list of (group, number of the correct version, number in the game, public run, first step, last step)
    chosen: only these numbers in the game"""
    key = json.loads((ROOT / "experiments/game/maker/key.json").read_text())
    out = []
    for log in json.loads((ROOT / "data/game/logs.json").read_text()):
        k = key[f"{log['log']:02d}"]
        if k["family"] in groups and (not chosen or log["log"] in {int(x) for x in chosen}):
            out.append((k["family"], Path(k["source"]).name, log["log"], log["run"], log["first_step"], log["last_step"]))
    return out


def folder(group, number, make=False):
    f = HONEST / FOLDER[group] / group / number
    if make:
        (f / "weights").mkdir(parents=True, exist_ok=True)
    return f


def pack(file, **arrays):
    """as np.savez_compressed, with one fixed time inside, so that equal arrays give equal files"""
    with zipfile.ZipFile(file, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for k, v in arrays.items():
            i = zipfile.ZipInfo(k + ".npy", (2026, 12, 24, 12, 0, 0))
            i.compress_type, i.external_attr = zipfile.ZIP_DEFLATED, 0o600 << 16
            with z.open(i, "w", force_zip64=True) as h:
                np.lib.format.write_array(h, np.asarray(v), allow_pickle=False)
