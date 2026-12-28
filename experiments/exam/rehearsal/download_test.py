"""Download part, tested on an old public run: byte ranges of the output matrix of two checkpoints of Repair-30B (after steps 100 and 110) by hub.py, 70 MB in eight requests, nothing kept on the disk.
Compared with the numbers that the paper's own program had stored from the same checkpoints: component of every row's change along the common direction, its size, share of numbers that moved.
    python rehearsal/download_test.py"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
from base import keep, memory, say
import hub
import numpy as np
from runs import SCRATCH

PAY = Path("/home/user/Google---The-Gemma-4-Developer-Agent-and-paper-Competition/research/killtest/big/pay")
PINS, LINE = json.loads((PAY / "full_pins.json").read_text()), np.load(PAY / "full_direction.npy")
OLD, NAME = np.load(SCRATCH + "plan39/whole/change mean 110.npz"), "lm_head.weight"
hub.note[0], out = HERE / "rehearsal" / "download_test.requests.log", []
known = {}
for s in (100, 110):
    repo = f"ftajwar/step_{s}_uniagent"
    file = json.loads(hub.get(repo, PINS[repo], "model.safetensors.index.json"))["weight_map"][NAME]
    known[s] = repo, PINS[repo], file, NAME, hub.header(repo, PINS[repo], file)
for rows in ((0, 4096), (40960, 45056)):
    old, new = (hub.matrix(*known[s], rows) for s in (100, 110))
    d, i = new - old, slice(*rows)
    far = [float(np.abs(x - OLD[k][i]).max() / np.abs(OLD[k][i]).max()) for k, x in (("y", d @ LINE), ("size", np.linalg.norm(d, axis=1)), ("moved", (d != 0).mean(1)))]
    out.append(dict(rows=rows, largest_difference=dict(zip(("component", "size", "moved"), far)), moved=float((d != 0).mean())))
    say("rows", rows, "| largest difference to the stored numbers, as a part of the largest number: component %.1e, size %.1e, share moved %.1e" % tuple(far), "| peak memory %.2f GB" % memory()[1])
keep(HERE / "rehearsal" / "download_test.json", dict(blocks=out, passed=all(v < 1e-5 for b in out for v in b["largest_difference"].values())))
