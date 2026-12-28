"""The rewards of Repair-32B, first half: take the trainer's own batch files out of the public archive, and leave them unopened.

    WORK=<folder> python truth.py                reads the archive over the network (45.4 GB)
    WORK=<folder> python truth.py <file>         reads a copy of the archive on the disk

The archive holds 11,584 files train_data/<step>_<rank>.pt. Each is a zip archive with one description and many stores of numbers. All
parts up to 64 kB are kept as they are, of the larger ones (tokens, masks, probabilities) only the size and the first bytes. Nothing is
unpacked further here: when this program ran, the reading was not sealed yet.

Writes WORK/repair32/batches/small_<step>.zip. Needs pyarrow, 1 GB of memory, 0.12 GB of disk, forty minutes."""

import io
import os
import sys
import tarfile
import time
import zipfile

from common import W
from flow import archive

OUT = W + "batches/"
os.makedirs(OUT, exist_ok=True)
flow, stream = archive(sys.argv[1] if len(sys.argv) > 1 else None)
tar, texts, batches, say_at, t0 = tarfile.open(fileobj=stream, mode="r|", bufsize=1 << 22), 0, 0, 0, time.time()
for m in tar:
    if m.isfile() and m.name.endswith(".pt"):
        batches += 1
        base = m.name.split("/")[-1][:-3]
        z = zipfile.ZipFile(io.BytesIO(tar.extractfile(m).read()))
        with zipfile.ZipFile(f"{OUT}small_{base.split('_')[0]}.zip", "a", zipfile.ZIP_DEFLATED) as out:
            for part in z.infolist():
                x, name = z.read(part), base + "/" + part.filename.split("/", 1)[-1]
                out.writestr(name if len(x) <= 65536 else f"{name}.CUT{len(x)}", x if len(x) <= 65536 else x[:64])
    elif m.isfile():
        texts += 1
    tar.members = []
    if time.time() - say_at > 60:
        say_at = time.time()
        print(f"{say_at - t0:.0f} s, {(flow.at if flow else 0) / 1e9:.1f} GB read, {texts} other files, {batches} batch files", flush=True)
print("done:", texts, "other files,", batches, "batch files")
