"""The rewards of Repair-32B, second half: one table out of the trainer's batch files. Prints counts, no reward.

It ran after the order of the log was sealed, and nobody looked at a reward in its table before the reading was sealed, too.

The descriptions are Python pickles, which can run programs when they are opened. So they are opened with a closed reader: it knows six
harmless names, tensors stay empty stubs, and anything else is refused.

Reads  WORK/repair32/batches/small_<step>.zip (truth.py)
Writes WORK/truth32.npz. One entry is one place in a batch file (741,376, the same response stands in several of them):
    step, filestep, rank, place      step (as written in the file, and in its name), rank of the machine, place in the file
    sample                           running number of the response, as in the log
    total, response                  tokens in all, of the response
    reward                           the advantage that was used: reward minus the mean reward of the other seven responses
    truncated                        cut off
and raw_steps, raw: for every step the 512 rewards (0 or 1), in the order of the running numbers. A minute, 1 GB of memory."""

import collections
import glob
import io
import pickle
import re
import zipfile

import numpy as np
from common import W, WORK


def rebuild(storage, offset, size, stride, *rest):
    return ("tensor", storage, offset, tuple(size))


KNOWN = {
    ("torch._utils", "_rebuild_tensor_v2"): rebuild,
    ("torch", "LongStorage"): "int64",
    ("torch", "IntStorage"): "int32",
    ("torch", "FloatStorage"): "float32",
    ("torch", "BoolStorage"): "bool",
    ("collections", "OrderedDict"): collections.OrderedDict,
}


class Closed(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) in KNOWN:
            return KNOWN[module, name]
        raise pickle.UnpicklingError(f"refused {module}.{name}")

    def persistent_load(self, p):
        return p  # ("storage", type, key, place, count)


COLUMNS = dict(total="total_lengths", response="response_lengths", reward="rewards", truncated="truncated", sample="sample_indices")
table, raw = collections.defaultdict(list), {}
for f in sorted(glob.glob(W + "batches/small_*.zip"), key=lambda x: int(re.findall(r"small_(\d+)", x)[0])):
    step, z = int(re.findall(r"small_(\d+)", f)[0]), zipfile.ZipFile(f)
    for name in z.namelist():
        if not name.endswith("data.pkl"):
            continue
        d = Closed(io.BytesIO(z.read(name))).load()
        r = d["rollout_data"]
        n = len(r["total_lengths"])
        assert all(len(r[k]) == n for k in COLUMNS.values()), (name, "columns of different length")
        table["step"] += [d["rollout_id"]] * n
        table["filestep"] += [step] * n
        table["rank"] += [d["rank"]] * n
        table["place"] += list(range(n))
        for k, there in COLUMNS.items():
            table[k] += [float(x) if k == "reward" else int(x) for x in r[there]]
        rewards = [float(x) for x in r["raw_reward"]]
        assert raw.setdefault(step, rewards) == rewards, (name, "the machines disagree about the rewards")
steps = sorted(raw)
table = {k: np.array(v) for k, v in table.items()}
np.savez(WORK / "truth32.npz", **table, raw_steps=np.array(steps), raw=np.array([raw[s] for s in steps]))
print(len(table["step"]), "places,", len(np.unique(table["sample"])), "responses,", len(steps), "steps,", steps[0], "to", steps[-1])
