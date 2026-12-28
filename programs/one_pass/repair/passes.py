"""One pass of a checkpoint of Repair-32B or Repair-30B over logged responses: the log-probability of every response token with loss.

    export WORK=work PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    python passes.py bring 32 169                   downloads a checkpoint to WORK/repair32/disk (65 GB; 61 GB for Repair-30B)
    python passes.py pass 32 169 a                  after texts_32b.py. 120 responses in 14 minutes, 2,400 tokens a second
    python passes.py pass 32 179 a b
    python passes.py pass 30 120 near_used near_dropped                    after texts_30b.py. 80 responses in 5 minutes
    python passes.py pass 30 130 near_used near_dropped far_used far_dropped
    python passes.py temperature 32 179 a           at which temperature does the checkpoint give back the logged numbers best? (at 1)

Needs one card with 80 GB (72 GB are used) and torch 2.5 or newer. make_data.py takes the times from the log: add
2>&1 | tee -a work/repair32/results/log_r32.txt
Reads WORK/repair32/texts/<part>.npz, WORK/repair30/texts/<part>.npz. Writes results/r32_<checkpoint>_<part>.npz, r30_...: lp, one number
per token with loss; many (tokens with loss per response), gap (mean distance from the log per response), number or row."""

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from qwen import Moe, Net, names

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import fetch  # noqa: E402

WORK = Path(os.environ.get("WORK", "work"))
REPO_32, REVISION_32 = "PGCodeLLM/AgenticRL-blackbox-260401_231502_cd7fb81c", "baed682659a37b094d7d0b37e58da652c4664a46"
REPO_30 = "ftajwar/step_{}_uniagent_ours"
REVISION_30 = {130: "9c43369b4cccc22a92c17f36f1c5e2854bd56895", 120: "24385dc9f3bb00c0eda9e62b7e6c017ff773dae9"}
say = lambda *x: print(time.strftime("%H:%M:%S"), *x, flush=True)


def net_32(c: int, device: str | None) -> Net | None:
    """device None: only to the disk"""
    within, w, t = f"global_step_{c}/", {}, time.time()
    config = json.loads(fetch.small(REPO_32, within + "config.json", REVISION_32))
    disk = WORK / f"repair32/disk/r32_{c}"
    for name, x in fetch.model(REPO_32, REVISION_32, disk, names(config["num_hidden_layers"]), within=within):
        if device:
            w[name] = x.to(device, torch.float32 if "norm" in name else torch.bfloat16)
    say(f"checkpoint {c}:", "on the card" if device else "on the disk", f"after {time.time() - t:.0f} s")
    return Net(w, config) if device else None


def net_30(c: int, device: str | None) -> Moe | None:
    repo, pin, disk, t = REPO_30.format(c), REVISION_30[c], WORK / f"repair30/disk/r30_{c}", time.time()
    index = json.loads(fetch.small(repo, "model.safetensors.index.json", pin))["weight_map"]
    files = [fetch.whole(repo, f, pin, disk / f) for f in sorted(set(index.values()))]
    say(f"checkpoint {c}: on the disk after {time.time() - t:.0f} s")
    if not device:
        return None
    config = json.loads(fetch.small(repo, "config.json", pin))
    w, boxes, many = {}, {}, config.get("num_experts") or config["num_local_experts"]
    for f in files:
        x = fetch.Tensors(f)
        for name in x.head:
            if ".experts." in name:  # model.layers.<n>.mlp.experts.<e>.<matrix>.weight
                n, e, k = int(name.split(".")[2]), int(name.split(".")[5]), name.split(".")[6]
                box = boxes.setdefault((n, k), [None] * many)
                box[e] = x[name]
                if all(b is not None for b in box):
                    w[f"layers.{n}.{k}"] = torch.stack(boxes.pop((n, k))).to(device)
            else:
                w[name] = x[name].to(device, torch.float32 if "norm" in name else torch.bfloat16)
    if boxes:
        raise ValueError(f"experts are missing: {list(boxes)[:3]}")
    say(f"checkpoint {c}: on the card after {time.time() - t:.0f} s")
    return Moe(w, config)


def texts(run: str, part: str) -> list[tuple]:
    """(number or row, prompt, response, logged log-probabilities, mask) of every response"""
    with np.load(WORK / f"repair{run}/texts/{part}.npz", allow_pickle=False) as z:
        z = {k: z[k] for k in z.files}
    cut = lambda k, n: np.split(z[k], np.cumsum(z[n])[:-1])
    who = z["number"] if "number" in z else np.arange(len(z["ask_n"]))
    return list(zip(who, cut("ask", "ask_n"), cut("say", "say_n"), cut("known", "say_n"), cut("mask", "say_n")))


def chances(net: Net, ask: np.ndarray, answer: np.ndarray, **how) -> np.ndarray:
    words = torch.from_numpy(np.concatenate([ask, answer]).astype(np.int64)).to(net.w["lm_head.weight"].device)
    return net.chances(words, len(ask), **how).float().cpu().numpy()


def read(run: str, c: int, parts: list[str], net: Net | None = None) -> None:
    for p in parts:
        out = WORK / f"repair{run}/results/r{run}_{c}_{p}.npz"
        if out.exists():
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        net = net or dict(zip(("32", "30"), (net_32, net_30)))[run](c, "cuda")
        found, begin, done, rows = [], time.time(), 0, texts(run, p)
        for who, ask, answer, known, mask in rows:
            (lp,) = chances(net, ask, answer, part=8192 if run == "32" else 16384)
            found.append((int(who), lp[mask], float(np.abs(lp - known)[mask].mean())))
            done += len(ask) + len(answer)
            if len(found) % 10 == 1:
                speed = f"{done / (time.time() - begin):.0f} tokens a second"
                say(f"checkpoint {c}, part {p}, {len(found)} of {len(rows)}: distance per token {found[-1][2]:.4f}, {speed}")
        who, lp, gap = zip(*found)
        size = np.array([len(x) for x in lp])
        name = "number" if run == "32" else "row"
        np.savez_compressed(out, **{name: np.array(who)}, lp=np.concatenate(lp), many=size, gap=np.array(gap))
        say(f"checkpoint {c}, part {p}: {len(found)} responses, middle distance per token {np.median(gap):.4f}, {speed}")


def temperature(run: str, c: int, part: str, net: Net | None = None) -> None:
    """A sampler may divide by a temperature before it writes down probabilities, and this log does not state it. Mean distance from the
    logged values, first eight responses, on a grid of 0.05"""
    grid, off = tuple(np.arange(0.1, 1.31, 0.05).round(2).tolist()), []
    net = net or dict(zip(("32", "30"), (net_32, net_30)))[run](c, "cuda")
    for _, ask, answer, known, mask in texts(run, part)[:8]:
        off.append(np.abs(chances(net, ask, answer, heat=grid) - known)[:, mask].mean(1))
    say("distance per token by temperature:", *(f"{h:.2f}: {x:.4f}" for h, x in zip(grid, np.mean(off, 0))))


if __name__ == "__main__":
    what, run, c, *parts = sys.argv[1:]
    if what == "bring":
        dict(zip(("32", "30"), (net_32, net_30)))[run](int(c), None)
    elif what == "pass":
        read(run, int(c), parts)
    else:
        temperature(run, int(c), parts[0])
