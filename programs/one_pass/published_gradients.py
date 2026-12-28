"""Coding-32B: products of the gradients that its trainer has published with each other and with the changes of the adapter.

    WORK=work python published_gradients.py log changes gradients

The trainer stored for every response a random projection of its gradient, 2^22 numbers in 16 bits (lora/projection.py). Products of two
projections are close to the products of the gradients themselves, so nothing larger has to be kept. Parts, each from public files:
    log         steps 60 to 149, 360 files, 0.6 GB. Writes view.npz (steps, n = tokens, cut = cut off, grp = prompt of the step) and
                truth.npz (adv = advantage, mask = tokens with loss), both [steps, 64 responses]
    changes     the adapters of seven checkpoints, 0.5 GB each, put through the same projection: a minute each. Writes
                projected/<checkpoint>.npy and changes.npz: names, G<k> (products of the changes against checkpoint 100 with each other
                from the first k numbers)
    gradients   steps 60 to 149, 360 files of 134 MB, 48 GB of traffic, 2.5 GB of memory; an hour. Writes gradients.npz: step, row, norm2
                (squared length), prod (products with the changes; [responses, first 2^16, 2^18, 2^20, 2^22 numbers, changes, halves A and B
                of the adapter]), C65536 and C262144 (cosines of all responses with each other)
All below WORK/published. published_fits.py goes on from there. Needs torch (for its fast sums, on the processor) and numpy 2."""

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE / "lora")]
from fetch import Remote, Tensors, small, tree, whole  # noqa: E402
from olmo import MODULES  # noqa: E402
from projection import KEPT, places, signs, walsh  # noqa: E402

OUT = Path(os.environ.get("WORK", "work")) / "published"
RUN, REVISION = "datasets/apollo-research/rl-dynamics-run-3", "3419010642a7c8b6e7a91657f1d5cc6a0ce6c577"
STEPS, CHECKPOINTS = range(60, 150), (70, 80, 90, 100, 110, 120, 150)
NAMES = sorted(str(c) for c in CHECKPOINTS if c != 100)  # changes against checkpoint 100
LAYER, FEW = 2**22, 2**18  # numbers of the adapter in one layer; numbers of a gradient behind the cosines
STOPS = np.array([2**16, 2**18, 2**20, KEPT])
bf16 = lambda x: (np.asarray(x).astype(np.uint32) << 16).view(np.float32)


def rows(u: int) -> list[dict]:
    """the 64 responses of a step in the order of the gradients: 16 of each of the trainer's four processes"""
    file = "run/rollouts/generation/stream_batch_{:06d}/rank_{:02d}.jsonl"
    return [json.loads(line) for rank in range(4) for line in small(RUN, file.format(u, rank), REVISION).splitlines()]


def log() -> None:
    out = {k: [] for k in ("n", "cut", "grp", "adv", "mask")}
    for u in STEPS:
        xs = rows(u)
        assert len(xs) == 64
        out["n"].append([len(x["completion_token_ids"]) for x in xs])
        out["cut"].append([x["is_truncated"] for x in xs])
        out["grp"].append([x["group_index"] for x in xs])
        out["adv"].append([x["advantage"] for x in xs])
        out["mask"].append([sum(x["training_completion_mask"]) for x in xs])
    out = {k: np.array(v) for k, v in out.items()}
    np.savez(OUT / "view.npz", steps=np.array(STEPS), **{k: out[k] for k in ("n", "cut", "grp")})
    np.savez(OUT / "truth.npz", steps=np.array(STEPS), **{k: out[k] for k in ("adv", "mask")})


class Projection:
    """A number of the adapter stands at layer * 2^22 + rest, so the transform of all 2^28 numbers is one of 64 layers times one of 2^22
    numbers: one layer at a time is enough"""

    def __init__(self) -> None:
        self.sign, at = torch.from_numpy(signs()), places()
        self.high, self.low = at >> 22, torch.from_numpy(at & (LAYER - 1))

    def __call__(self, layer: int, x: torch.Tensor) -> np.ndarray:
        """x: the 2^22 numbers of one layer -> its part of the 2^22 projected numbers"""
        y = walsh(x * self.sign[layer * LAYER : (layer + 1) * LAYER])[self.low].numpy()
        return y * (1 - 2 * (np.bitwise_count(self.high & layer) & 1).astype(np.float32)) * np.float32(KEPT**-0.5)


def halves(t: Tensors, layer: int) -> list[torch.Tensor]:
    """the numbers of one layer in the order of the trainer's flat gradient (matrix after matrix, A before B), with B or A set to zero"""
    key = "base_model.model.model.layers.{}.{}.lora_{}.weight"
    parts = [(half, t[key.format(layer, m, half)].float().flatten()) for m in MODULES for half in "AB"]
    return [torch.cat([x if half == want else 0 * x for half, x in parts]) for want in "AB"]


def changes() -> None:
    project, base = Projection(), None
    (OUT / "projected").mkdir(exist_ok=True)
    for c in (100, *map(int, NAMES)):
        file = f"run/checkpoints/checkpoint-{c}/adapter_model.safetensors"
        t = Tensors(whole(RUN, file, REVISION, OUT / f"adapters/{c}.safetensors"))
        x = np.zeros((2, KEPT), np.float32)
        for layer in range(64):
            for half, numbers in enumerate(halves(t, layer)):
                x[half] += project(layer, numbers)
        if c == 100:
            base = x
        else:
            np.save(OUT / f"projected/{c}.npy", ((x - base) * 2048).astype(np.float16))
        print(time.strftime("%H:%M:%S"), "checkpoint", c, flush=True)
    products_of_changes()


def products_of_changes() -> None:
    x = [np.load(OUT / f"projected/{c}.npy", mmap_mode="r") for c in NAMES]
    total, out = np.zeros((2 * len(x), 2 * len(x))), {}
    for a in range(0, KEPT, 2**16):
        y = np.concatenate([z[:, a : a + 2**16].astype(np.float64) for z in x]) / 2048
        total += y @ y.T
        if a + 2**16 in STOPS:
            out[f"G{a + 2**16}"] = total * (KEPT / (a + 2**16))
    np.savez(OUT / "changes.npz", names=np.array(NAMES), **out)


def published(u: int):
    """the 64 projected gradients of a step, one after the other; nothing is unpickled"""
    attempt = next(x["path"] for x in tree(RUN, f"gradients/step_{u:06d}", REVISION) if "attempt_" in x["path"])
    for rank in range(4):
        far = Remote(RUN, f"{attempt}/rank_{rank:02d}/sketches/score_function_train.pt", REVISION)
        head = bytes(far.read(0, 4096))
        at = head.index(b"archive/data/0")  # the raw numbers follow this entry of the zip file
        start = at + len(b"archive/data/0") + int.from_bytes(head[at - 2 : at], "little")
        for r in range(16):
            yield np.frombuffer(bytes(far.read(start + 2 * r * KEPT, start + 2 * (r + 1) * KEPT)), np.uint16)


def products(x: np.ndarray, change: np.ndarray) -> tuple[np.ndarray, float]:
    """of one gradient with all changes, after the first 2^16, 2^18, 2^20 and all numbers, in the scale of all; and its squared length.
    Sums of 4,096 products in 32 bits, sums of these in 64 bits"""
    piece = x.reshape(-1, 4096)
    some = np.einsum("ck,mck->cm", piece, change.reshape(len(change), -1, 4096)).astype(np.float64).cumsum(0)
    return some[STOPS // 4096 - 1] * (KEPT / STOPS)[:, None], float(np.einsum("ck,ck->c", piece, piece).astype(np.float64).sum())


def cosines(far: np.ndarray, unit: np.ndarray, norm2: np.ndarray) -> dict[str, np.ndarray]:
    G, size, out = np.zeros((len(far), len(far)), np.float32), np.sqrt(np.maximum(norm2, 1e-30)), {}
    for a in range(0, FEW, 8192):
        x = far[:, a : a + 8192].astype(np.float32) * (unit / size * (KEPT / FEW) ** 0.5)[:, None].astype(np.float32)
        G += x @ x.T
        if a + 8192 in (2**16, FEW):
            out[f"C{a + 8192}"] = (G * (FEW / (a + 8192))).astype(np.float16)
    return out


def gradients() -> None:
    change = np.concatenate([np.load(OUT / f"projected/{c}.npy").astype(np.float32) for c in NAMES]) / 2048
    many = 64 * len(STEPS)
    far, unit, norm2, prod = np.zeros((many, FEW), np.int8), np.zeros(many), np.zeros(many), np.zeros((many, 4, len(change)))
    i = 0
    for u in STEPS:
        for raw in published(u):
            x = bf16(raw)
            prod[i], norm2[i] = products(x, change)
            if norm2[i]:  # the first numbers in 8 bits, to keep all responses in memory
                unit[i] = np.sqrt((x[:FEW] ** 2).mean()) / 25
                far[i] = np.clip(np.round(x[:FEW] / unit[i]), -127, 127)
            i += 1
        print(time.strftime("%H:%M:%S"), "step", u, flush=True)
    out = dict(step=np.repeat(STEPS, 64), row=np.tile(np.arange(64), len(STEPS)), norm2=norm2, names=np.array(NAMES))
    np.savez(OUT / "gradients.npz", prod=prod.reshape(many, 4, -1, 2), **out, **cosines(far, unit, norm2))


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for part in sys.argv[1:] or ("log", "changes", "gradients"):
        dict(log=log, changes=changes, gradients=gradients)[part]()
