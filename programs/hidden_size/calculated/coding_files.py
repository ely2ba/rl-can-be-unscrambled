"""The checkpoints of the Coding-32B runs: 20 late matrices B of the adapter, as stored (16-bit numbers). A module.

Takes them from coding_32b/ ("B <run> <step>.npy"), else fetches the 20 tensors by range requests from the public repositories at
the pinned revisions and keeps them in hidden_reward/ckpt/ if that folder exists."""

from common import *
import json, urllib.error
from concurrent.futures import ThreadPoolExecutor

D16 = CODING
KEEP = HERE + "ckpt/"
PINS = {
    "parent": "6cd3cb77d585c5cef075dcaabdfec7cf3c932ac9",
    "run-1": "d396641eb2286ad92670f1caf6323954ea966fdf",
    "run-2": "369e53b995c18aad462a318348686b0e65ede0a4",
}
_have = {}
_net = ThreadPoolExecutor(8)


def f32(b):
    return (b.astype(np.uint32) << 16).view(np.float32)


def get(url, first, last, where=None):
    """bytes first..last-1; a pause when the server asks for one (3,000 look-ups in 5 minutes for the whole machine). where: takes the address of the file itself, so that a checkpoint costs one look-up"""
    import urllib.request

    for go in range(60):
        wait = min(5 * (go + 1), 20)
        try:
            with urllib.request.urlopen(
                urllib.request.Request(url, headers={"User-Agent": "python-client", "Range": f"bytes={first}-{last - 1}"}), timeout=40
            ) as r:
                x = r.read()
                if where is not None:
                    where.append(r.geturl())
            if len(x) == last - first:
                return x
        except urllib.error.HTTPError as e:
            if e.code in (401, 403, 404, 416):
                raise
            if e.code == 429:
                wait = min(int(e.headers.get("Retry-After") or 20) + 1, 25)
        except OSError:
            pass
        _naps.append(wait)
        time.sleep(wait)
    raise OSError("gave up on " + url[:80])


_head, _naps, _at = {}, [], {}
if os.path.exists(HERE + "ckpt_addresses.json"):
    _at.update(
        {(k.split("|")[0], int(k.split("|")[1])): tuple(v) for k, v in json.load(open(HERE + "ckpt_addresses.json")).items()}
    )  # addresses.py, valid for an hour


def address(run, c):
    """one look-up: address of the file itself and length of its table"""
    HUB = "https://huggingface.co/"
    import struct

    at = []
    n = struct.unpack(
        "<Q",
        get(
            f"{HUB}datasets/apollo-research/rl-dynamics-{run}/resolve/{PINS[run]}/run/checkpoints/checkpoint-{c}/adapter_model.safetensors",
            0,
            8,
            at,
        ),
    )[0]
    return at[-1], n


def look_up(keys):
    """all look-ups of a program in one go (they are valid for an hour)"""

    def one(q):
        try:
            _at[q] = address(*q)
        except urllib.error.HTTPError:
            pass  # the first checkpoint of a branch is the parent's

    list(_net.map(one, [q for q in dict.fromkeys(keys) if q not in _at and q[1] > 0]))


def fetch(run, c):
    url, n = _at[run, c] if (run, c) in _at else address(run, c)
    try:
        if (run, n) not in _head:
            _head[run, n] = json.loads(
                get(url, 8, 8 + n)
            )  # same names, shapes and places in all checkpoints whose table has the same length
        head, start = _head[run, n], 8 + n
        names = [
            f"base_model.model.model.layers.{n_}.{k}.lora_B.weight" for n_ in range(48, 58) for k in ("self_attn.o_proj", "mlp.down_proj")
        ]

        def one(name):
            x = head[name]
            a, b = x["data_offsets"]
            assert x["dtype"] == "BF16" and x["shape"] == [5120, 32]
            return np.frombuffer(get(url, start + a, start + b), "<u2").reshape(5120, 32)

        return np.ascontiguousarray(np.stack(list(_net.map(one, names))))  # eight requests at a time; the threads only wait for the network
    except urllib.error.HTTPError:
        if (run, c) not in _at:
            raise
        del _at[run, c]
        return fetch(run, c)  # address no longer valid


def ckpt(run, c):
    if (run, c) in _have:
        return _have[run, c]
    f = D16 + f"B {run} {c}.npy"
    g = KEEP + f"{run}_{c:03d}.npy"
    if c == 0:
        x = np.zeros((20, 5120, 32), np.uint16)
    elif os.path.exists(f):
        x = np.load(f)
    elif os.path.exists(g):
        x = np.load(g)
    else:
        try:
            x = fetch(run, c)
        except Exception as e:  # the first checkpoint of a branch is the parent's
            if run == "parent" or c > {"run-1": 75, "run-2": 75}[run]:
                raise
            x = fetch("parent", c)
    _have[run, c] = np.ascontiguousarray(x)
    while len(_have) > 5:
        _have.pop(next(iter(_have)))
    return _have[run, c]


def three(run, s):
    return ckpt(run, s - 1), ckpt(run, s), ckpt(run, s + 1)
