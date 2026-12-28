"""Fetches the late matrices B of every published checkpoint and of the start adapters; goes on where it stopped.

    python makeb.py

reads   davidafrica/mr-runs-<set>-<arm>-s<seed> and mr-ct-<arm> on Hugging Face, WORK/contest/queue.txt (start.py)
writes  WORK/logs/contest/b_<run>_<step>.npz, b_start-<arm>.npz (bf16 bits in two byte planes)"""

import sys

from getb import att
from lab import *

P = json.load(open(Path(__file__).with_name("settings.json")))
full = lambda n: f"base_model.model.model.language_model.layers.{n}"


def names(run):
    q = P["matrices"] if run.startswith(("rl32n", "start")) else P["matrices_other"]
    return [f"{n}.{att(n) if k == 'a' else 'mlp.down_proj'}" for n, k in q]


def save(out, repo_, step, nm):
    f = File(repo_, f"step_{step}/adapter/adapter_model.safetensors")
    x = np.array([f.bits(f"base_model.model.model.language_model.layers.{n}.lora_B.weight") for n in nm])
    np.savez_compressed(out + ".tmp.npz", high=(x >> 8).astype(np.uint8), low=(x & 255).astype(np.uint8), names=np.array(nm), step=step)
    os.replace(out + ".tmp.npz", out)


def size():
    t = 0
    for e in os.scandir(LAB):
        try:
            t += e.stat().st_size
        except FileNotFoundError:
            pass  # another program has just renamed it
    return t


if __name__ == "__main__":
    for arm, repo_, step in (
        ("sft-anti", "davidafrica/mr-ct-sft_anti", 64),
        ("sft-pro", "davidafrica/mr-ct-sft_pro", 64),
        ("opd-anti", "davidafrica/mr-ct-opd_anti", 40),
        ("opd-pro", "davidafrica/mr-ct-opd_pro", 60),
    ):
        out = LAB + f"b_start-{arm}.npz"
        if not os.path.exists(out):
            save(out, repo_, step, names("start"))
            print(arm, "start adapter", os.path.getsize(out) / 1e6, "MB", flush=True)
    order = list(dict.fromkeys(q.split()[0] for q in open(M + "queue.txt") if q.strip() and q[0] != "#"))
    for run in order:
        for step in sorted(int(m.group(1)) for p, _ in tree(run) if (m := re.match(r"step_(\d+)/adapter/adapter_model", p))):
            out = LAB + f"b_{run}_{step:03d}.npz"
            if os.path.exists(out):
                continue
            if size() > 4.45e9:
                print("disk limit", size() / 1e9, flush=True)
                sys.exit()
            t = time.time()
            save(out, repo(run), step, names(run))
            print(run, step, round(os.path.getsize(out) / 1e6, 2), "MB", round(time.time() - t, 1), "s", flush=True)
    print("nothing left", flush=True)
