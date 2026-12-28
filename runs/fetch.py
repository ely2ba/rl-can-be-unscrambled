"""Looks into the public runs without downloading them: file lists, single files, single tensors, single rows.

    python fetch.py runs                                         names, repositories and revisions that the paper uses
    python fetch.py list    <repository> [<part of the name>]    its files, with their sizes
    python fetch.py file    <repository> <file> [<copy>]         one file
    python fetch.py tensors <repository> <file>                  names, types and shapes in a .safetensors file
    python fetch.py tensor  <repository> <file> <tensor> [<first>:<last>] [<copy.npy>]     a tensor, or some of its rows

<file> can be `index` if a model is split into many files: the model's own index then says which file holds the tensor. The revision
comes from runs.json, so everybody reads the same bytes; <repository>@<revision> asks for another one. An example, 4 kB of a 61 GB model:

    python fetch.py tensor ftajwar/step_50_uniagent index model.embed_tokens.weight 83910:83911

In a program:  from fetch import Tensors; row = Tensors("ftajwar/step_50_uniagent").rows("model.embed_tokens.weight", 83910, 83911)
Nothing that is fetched is executed. Needs numpy. If the server asks for a pause, the program waits; please do not run many at once."""

import json
import re
import struct
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

HUB = "https://huggingface.co/"
KINDS = {"F64": "<f8", "F32": "<f4", "F16": "<f2", "I64": "<i8", "I32": "<i4", "U8": "u1", "BOOL": "?"}


def runs():
    """every repository of runs.json as {name: its entry}"""
    table = json.loads((Path(__file__).resolve().parent / "runs.json").read_text())
    return {x["repository"]: x for part in ("runs", "start_models", "other_files") for x in table[part]}


def place(repository):
    """-> (what the address begins with, repository, revision)"""
    name, _, revision = repository.removeprefix("datasets/").partition("@")
    known = runs().get(name, {})
    data = repository.startswith("datasets/") or known.get("kind") == "dataset"
    return "datasets" if data else "models", name, revision or known.get("revision", "main")


def address(repository, file):
    kind, name, revision = place(repository)
    return f"{HUB}{'datasets/' if kind == 'datasets' else ''}{name}/resolve/{revision}/{file}"


def get(url, first=None, last=None, tries=6):
    """the bytes from `first` up to, not including, `last`, or everything; with the headers of the answer"""
    head, pause = {} if last is None else {"Range": f"bytes={first}-{last - 1}"}, 2
    for _ in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=head), timeout=90) as answer:
                data = answer.read()
            if last is None or len(data) == last - first:
                return data, answer.headers
        except urllib.error.HTTPError as error:
            if error.code in (400, 401, 403, 404, 416):
                raise
            pause *= 4 if error.code == 429 else 1  # 429: "too many requests"
        except OSError:
            pass
        time.sleep(pause)
        pause *= 2
    raise OSError(f"gave up on {url}")


def files(repository):
    """[(name, bytes)] of all files at the pinned revision"""
    kind, name, revision = place(repository)
    url, out = f"{HUB}api/{kind}/{name}/tree/{revision}?recursive=true&limit=1000", []
    while url:
        page, headers = get(url)
        out += [(x["path"], x.get("size", 0)) for x in json.loads(page) if x["type"] == "file"]
        following = re.search(r'<([^>]+)>;\s*rel="next"', headers.get("Link") or "")
        url = following.group(1) if following else None
    return out


class Tensors:
    """the tensors of one .safetensors file, or of a model that is split into many; each is fetched when it is asked for"""

    def __init__(self, repository, file="index"):
        self.repository, self.where, self.heads = repository, None, {}
        if file == "index":
            self.where = json.loads(get(address(repository, "model.safetensors.index.json"))[0])["weight_map"]
        else:
            self.where = dict.fromkeys((k for k in self.head(file)[0] if k != "__metadata__"), file)

    def head(self, file):
        """what is in a file, and where its numbers begin"""
        if file not in self.heads:
            url = address(self.repository, file)
            size = 8 + struct.unpack("<Q", get(url, 0, 8)[0])[0]
            self.heads[file] = json.loads(get(url, 8, size)[0]), size
        return self.heads[file]

    def info(self, name):
        return self.head(self.where[name])[0][name]

    def rows(self, name, first, last):
        """rows first to last - 1 of a tensor; 16-bit numbers in the format bf16 become float32"""
        what, begin = self.info(name), self.head(self.where[name])[1] + self.info(name)["data_offsets"][0]
        shape = what["shape"]
        width = (what["data_offsets"][1] - what["data_offsets"][0]) // shape[0]
        raw = get(address(self.repository, self.where[name]), begin + first * width, begin + last * width)[0]
        if what["dtype"] == "BF16":
            flat = (np.frombuffer(raw, "<u2").astype(np.uint32) << 16).view(np.float32)
        else:
            flat = np.frombuffer(raw, KINDS[what["dtype"]])
        return flat.reshape(last - first, *shape[1:])

    def __getitem__(self, name):
        return self.rows(name, 0, self.info(name)["shape"][0])


def main(what="", repository="", *more):
    if what == "runs":
        for name, x in runs().items():
            print(f"{x.get('name', '-'):<14}{x['revision'][:8]}  {'datasets/' if x['kind'] == 'dataset' else ''}{name}")
    elif what == "list":
        for name, size in files(repository):
            if not more or more[0] in name:
                print(f"{size:>16,}  {name}")
    elif what == "file":
        data = get(address(repository, more[0]))[0]
        Path(more[1]).write_bytes(data) if len(more) > 1 else sys.stdout.buffer.write(data)
    elif what == "tensors":
        t = Tensors(repository, more[0])
        for name in t.where:
            print(f"{t.info(name)['dtype']:<6}{t.info(name)['shape']}  {name}")
    elif what == "tensor":
        t, span = Tensors(repository, more[0]), next((x for x in more[2:] if re.fullmatch(r"\d+:\d+", x)), None)
        x = t.rows(more[1], *map(int, span.split(":"))) if span else t[more[1]]
        copy = [x for x in more[2:] if x != span]
        np.save(copy[0], x) if copy else print(x.shape, x.dtype, x, sep="\n")
    else:
        print(__doc__)


if __name__ == "__main__":
    main(*sys.argv[1:])
