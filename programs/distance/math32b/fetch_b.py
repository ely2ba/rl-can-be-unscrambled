"""Fetches lora_B of self_attn.o_proj and mlp.down_proj, layers 40 to 63, of the six checkpoints, by range requests.

writes  dl/B_<checkpoint>.npy   [24 layers, 2 (attention, mlp), 5120, 64], raw 16-bit numbers (bf16)"""

import sys
from hub import *
import numpy as np

LAY = range(40, 64)


def piece(url, a, b):
    """range through the signed address behind the hub's redirect; asks the hub again only when that address has run out"""
    global live
    for k in range(6):
        if url not in live:
            pause()
            r = S.get(url, headers={"Range": "bytes=0-7"}, timeout=90)
            print(time.strftime("%H:%M:%S", time.gmtime()), url[:120], "address", r.status_code, file=LOG, flush=True)
            if r.status_code == 429:
                w = float(r.headers.get("Retry-After", 60)) + 1
                print("429, waiting", w, flush=True)
                time.sleep(w)
                continue
            r.raise_for_status()
            live = {url: r.url}
        pause()
        try:
            r = S.get(live[url], headers={"Range": f"bytes={a}-{b - 1}"}, timeout=90)
            print(time.strftime("%H:%M:%S", time.gmtime()), "piece", a, b, r.status_code, len(r.content), file=LOG, flush=True)
            if r.status_code == 206 and len(r.content) == b - a:
                return r.content
            if r.status_code == 429:
                w = float(r.headers.get("Retry-After", 60)) + 1
                print("429, waiting", w, flush=True)
                time.sleep(w)
                continue
            print("status", r.status_code, "again", flush=True)
        except requests.RequestException as e:
            print(type(e).__name__, "again", flush=True)
        live = {}
        time.sleep(5 * (k + 1))
    raise SystemExit("gave up")


live = {}
for c in (50, 100, 150, 200, 250, 300):
    out = HOME + f"dl/B_{c}.npy"
    if os.path.exists(out):
        continue
    F = File("ReasoningRegisters/olmo32b-cue", f"checkpoint-{c}/adapter_model.safetensors", RUN_AT)
    X = np.zeros((len(LAY), 2, 5120, 64), np.uint16)
    t = time.time()
    for i, l in enumerate(LAY):
        for j, n in enumerate(("self_attn.o_proj", "mlp.down_proj")):
            a, b, e = F.place(f"base_model.model.model.layers.{l}.{n}.lora_B.weight")
            assert e["dtype"] == "BF16" and e["shape"] == [5120, 64]
            X[i, j] = np.frombuffer(piece(F.url, a, b), "<u2").reshape(5120, 64)
    np.save(out + ".part.npy", X)
    os.replace(out + ".part.npy", out)
    print(time.strftime("%H:%M:%S", time.gmtime()), "save", c, round(time.time() - t), "s", flush=True)
print("end", flush=True)
