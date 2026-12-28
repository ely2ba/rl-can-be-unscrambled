"""Repair-30B, second program: byte ranges of public files on Hugging Face over one connection that stays open; it waits when the server
says so. A module. Revisions: ../../full_weights/full_pins.json."""

import json, os, struct, time, requests, numpy as np

HF = "https://huggingface.co/"
PAY = os.path.dirname(os.path.abspath(__file__)) + "/../../full_weights/"
PINS = json.load(open(PAY + "full_pins.json"))
BASE = "Qwen/Qwen3-30B-A3B-Instruct-2507"
V = 151936
DM = 2048
LOG = {
    1: "datasets/ftajwar/uniagent-qwen3-30b-a3b-r2e-rollouts",
    2: "datasets/ftajwar/uniagent-qwen3-30b-a3b-r2e-rollouts-r2e_moe_maxrl_09111923",
}
SAVES = {1: list(range(0, 201, 10)), 2: list(range(0, 131, 10))}
s_ = requests.Session()
s_.headers["User-Agent"] = "python-client"
got = [0]


def get(url, a=None, b=None, tries=9):
    h = {"Range": f"bytes={a}-{b - 1}"} if b else {}
    wait = 3
    for i in range(tries):
        try:
            r = s_.get(url, headers=h, timeout=(15, 60))
            if r.status_code in (200, 206):
                x = r.content
                if b is None or len(x) == b - a:
                    got[0] += len(x)
                    return x
            elif r.status_code in (401, 403, 404, 416):
                raise FileNotFoundError(f"{r.status_code} {url[:140]}")
            elif r.status_code == 429:
                wait = max(wait, 60)
        except requests.RequestException:
            pass
        time.sleep(wait)
        wait = min(wait * 2, 90)
    raise OSError("gave up " + url[:140])


def repo(run, k):
    return BASE if k == 0 else f"ftajwar/step_{k}_uniagent" + ("_ours" if run == 2 else "")


class Tab:
    """one matrix (rows = words, 16-bit) of one save"""

    def __init__(s, run, k, name):
        r = repo(run, k)
        p = PINS.get(r, "main")
        f = json.loads(get(f"{HF}{r}/resolve/{p}/model.safetensors.index.json"))["weight_map"][name]
        s.u = f"{HF}{r}/resolve/{p}/{f}"
        n = struct.unpack("<Q", get(s.u, 0, 8))[0]
        h = json.loads(get(s.u, 8, 8 + n))[name]
        assert h["dtype"] == "BF16" and h["shape"] == [V, DM], h
        s.o = 8 + n + h["data_offsets"][0]

    def rows(s, a, b):
        return np.frombuffer(get(s.u, s.o + a * DM * 2, s.o + b * DM * 2), np.uint16).reshape(b - a, DM)


def f32(x):
    return (x.astype(np.uint32) << 16).view(np.float32)
