"""Which published versions of the library transformers stretch the token positions in all layers of OLMo 3?

The model has 64 layers. Only the 16 with full attention were built with stretched rotary positions (YaRN), the 48 with a sliding window
were not. A version is right if every layer gets the positions of its own kind, and wrong if one set is computed and handed to all layers.
This program reads that from the source, modeling_olmo3.py, in the published packages. Nothing is installed or executed.

    python library_versions.py [version ...]      without a name every version from 4.57.0 on; about 10 MB each

reads   pypi.org/pypi/transformers/json and the packages (checked against the published checksums)
writes  WORK/gaps/library_versions.json: version, released, withdrawn, positions, and the line of the source that shows it

Of the versions after 5.15.0 we looked only at 5.27.1."""

import hashlib
import io
import json
import os
import re
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

WORK = Path(os.environ.get("WORK", "work")) / "gaps"
FILE = "transformers/models/olmo3/modeling_olmo3.py"
ALL, OWN = "one set for all layers", "one set for each kind of layer"


def look(source):
    """-> (which positions the layers get, the line that computes or hands them over)"""
    lines = [x.strip() for x in source.splitlines()]
    one = [x for x in lines if x == "position_embeddings = self.rotary_emb(hidden_states, position_ids)"]
    own = [
        x
        for x in lines
        if re.fullmatch(r"position_embeddings=position_embeddings(_mapping)?\[.*attention_type\],|.*layer_types\[i\]\],", x)
    ]
    own = [x for x in own if x.startswith("position_embeddings=")]
    assert len(one) + len(own) == 1, "this version is written in another way: look at it yourself"
    return (ALL, one[0]) if one else (OWN, own[0])


def key(version):
    """for sorting: 5.0.0rc1 comes before 5.0.0"""
    a, b, c, candidate = re.fullmatch(r"(\d+)\.(\d+)\.(\d+)(?:rc(\d+))?", version).groups()
    return int(a), int(b), int(c), int(candidate or 99)


def entry(version, files, source):
    positions, line = look(source)
    day = min(f["upload_time"] for f in files)[:10]
    return dict(version=version, released=day, withdrawn=any(f["yanked"] for f in files), positions=positions, line=line)


def get(url):
    time.sleep(1)
    with urllib.request.urlopen(url, timeout=120) as answer:
        return answer.read()


def main(*chosen):
    releases = json.loads(get("https://pypi.org/pypi/transformers/json"))["releases"]
    named = [v for v, files in releases.items() if files and re.fullmatch(r"\d+\.\d+\.\d+(rc\d+)?", v)]
    out = []
    for version in chosen or sorted((v for v in named if key(v) >= (4, 57, 0, 0)), key=key):
        wheel = next(f for f in releases[version] if f["packagetype"] == "bdist_wheel")
        data = get(wheel["url"])
        assert hashlib.sha256(data).hexdigest() == wheel["digests"]["sha256"]
        out.append(entry(version, releases[version], zipfile.ZipFile(io.BytesIO(data)).read(FILE).decode()))
        print(*out[-1].values(), sep=" | ", flush=True)
        WORK.mkdir(parents=True, exist_ok=True)
        (WORK / "library_versions.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
