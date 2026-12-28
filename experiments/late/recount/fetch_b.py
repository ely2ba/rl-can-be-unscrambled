"""Late matrices B (o_proj, down_proj) of public adapters by byte ranges, one request at a time; written to WORK/second_program/.
python fetch_b.py <job> [<job> ...]     jobs: see JOBS"""

import json, os, struct, sys, time, urllib.error, urllib.request
import numpy as np

HUB, OUT = "https://huggingface.co/", os.environ.get("WORK", "work") + "/second_program/"
AISI = ("ai-safety-institute/reward-hacking-olmo3.1-32b-kl0.02-seed2", "fc584ffcb6af5f509c9b9d37dc5f6cb52bd974bd", "checkpoint-%d")
RUN3 = ("datasets/apollo-research/rl-dynamics-run-3", "3419010642a7c8b6e7a91657f1d5cc6a0ce6c577", "run/checkpoints/checkpoint-%d")
PARENT = ("datasets/apollo-research/rl-dynamics-parent", "6cd3cb77d585c5cef075dcaabdfec7cf3c932ac9", "run/checkpoints/checkpoint-%d")
JOBS = {
    "main390": (AISI, 390, range(48, 64)),
    "run3_157": (RUN3, 157, range(58, 64)),
    "parent60": (PARENT, 60, range(58, 64)),
    "main250": (AISI, 250, range(54, 64)),
    "main240": (AISI, 240, range(54, 64)),
    "main200": (AISI, 200, range(54, 64)),
    **{f"few{k}": (AISI, k, (60, 63)) for k in range(10, 391, 10)},
}


def ask(url, a, b, where=None):
    for k in range(20):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "python-client", "Range": f"bytes={a}-{b - 1}"}), timeout=90) as r:
                x = r.read()
                if where is not None:
                    where.append(r.geturl())
            time.sleep(1.2)
            if len(x) == b - a:
                return x
            why, wait = "short", 5
        except urllib.error.HTTPError as e:
            if e.code in (401, 404, 416):
                raise
            why, wait = e.code, int(e.headers.get("Retry-After") or 20 * (k + 1)) + 1
        except OSError as e:
            why, wait = str(e)[:60], 5 * (k + 1)
        print("  waiting", wait, "s:", why, flush=True)
        time.sleep(wait)
    raise OSError("gave up")


for job in sys.argv[1:]:
    (repo, rev, place), k, layers = JOBS[job]
    url, where = f"{HUB}{repo}/resolve/{rev}/{place % k}/adapter_model.safetensors", []
    n = struct.unpack("<Q", ask(url, 0, 8, where))[0]
    url = where[-1]
    head = json.loads(ask(url, 8, 8 + n))
    out = []
    for i in layers:
        for kind in ("self_attn.o_proj", "mlp.down_proj"):
            x = head[f"base_model.model.model.layers.{i}.{kind}.lora_B.weight"]
            assert x["dtype"] == "BF16" and x["shape"] == [5120, 32], x
            a, b = x["data_offsets"]
            out.append(np.frombuffer(ask(url, 8 + n + a, 8 + n + b), "<u2").reshape(5120, 32))
    np.save(OUT + "B_" + job + ".npy", np.stack(out))
    print(time.strftime("%H:%M:%S"), job, np.stack(out).shape, "lm_head or embedding in the adapter:", [q for q in head if "lm_head" in q or "embed" in q], flush=True)
