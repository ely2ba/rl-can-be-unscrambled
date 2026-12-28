"""The model, the adapters, the texts and the kept gradient numbers, wherever they are at the moment: far away, on the disk, in the memory
or on the graphics card. A module of card.py."""

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from gradients import places
from olmo import MODULES, NORMS, Net, Shape
from tables import Batch, Clock
from torch import Tensor

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import fetch  # noqa: E402

KEY = "base_model.model.model.layers.{}.{}.lora_{}.weight"  # name of a half in the adapter's file


class Store:
    """root: a folder with input/ (made by texts.py); results/ and disk/ are made there"""

    def __init__(self, root: Path, device: str, kind: torch.dtype) -> None:
        self.input, self.out, self.disk = root / "input", root / "results", root / "disk"
        self.device, self.kind = torch.device(device), kind
        self.plan, self.runs = (json.loads((self.input / f).read_text()) for f in ("plan.json", "runs.json"))
        self.halves, self.numbers, self.net = {}, {}, None
        for f in (self.out, self.disk):
            f.mkdir(parents=True, exist_ok=True)
        start = self.disk / "started.json"
        if not start.exists():
            start.write_text(json.dumps(dict(at=time.time())))
        self.end = json.loads(start.read_text())["at"] + 3600 * self.plan["hours"]  # the limit counts from the first start on

    def say(self, *x: object) -> None:
        print(time.strftime("%H:%M:%S"), f"{(self.end - time.time()) / 60:4.0f} min left |", *x, flush=True)

    def base(self) -> None:
        """Brings the start model onto the card, in 16 bits"""
        repo, revision = self.runs["base"]
        s = Shape.of(json.loads(fetch.small(repo, "config.json", revision)))
        layer, rest, t = [{} for _ in range(s.layers)], {}, time.time()
        inner = [f"model.layers.{n}.{m}.weight" for n in range(s.layers) for m in (*MODULES, *NORMS)]
        for name, x in fetch.model(
            repo, revision, self.disk / "base", ["model.embed_tokens.weight", *inner, "model.norm.weight", "lm_head.weight"]
        ):
            x = x.to(self.device, torch.float32 if "norm" in name else self.kind)
            if ".layers." in name:
                n, m = name.removesuffix(".weight").removeprefix("model.layers.").split(".", 1)
                layer[int(n)][m] = x
                if m == NORMS[-1] and int(n) % 8 == 7:
                    self.say(f"layer {n} is there, {time.time() - t:.0f} s")
            else:
                rest[name] = x
        self.net = Net(s, layer, rest["model.embed_tokens.weight"], rest["model.norm.weight"], rest["lm_head.weight"], [])
        free = f"{torch.cuda.mem_get_info()[0] / 1e9:.1f} GB free" if self.device.type == "cuda" else ""
        self.say(f"the model is on the card after {time.time() - t:.0f} s", free)

    def half(self, run: str, s: int) -> dict[str, Tensor]:
        """The adapter after s updates, in 16 bits, in the memory of the machine (the last three)"""
        if (run, s) not in self.halves:
            r = self.runs["runs"].get(run) or self.runs["proof"]
            file = f"{r.get('folder', '')}checkpoint-{s}/adapter_model.safetensors"
            t = fetch.Tensors(fetch.whole(r["repo"], file, r["revision"], self.disk / "adapters" / f"{run}_{s}.safetensors"))
            while len(self.halves) > 2:
                self.halves.pop(next(iter(self.halves)))
            self.halves[run, s] = {k: t[k] for k in t.head}
        return self.halves[run, s]

    def put_on(self, run: str, a: int, b: int, t: float) -> None:
        """The net gets the adapter at the place t of the straight line from checkpoint a to checkpoint b"""
        x, y, layers = self.half(run, a), self.half(run, b), range(self.net.shape.layers)
        blend = lambda k: torch.lerp(x[k].to(self.device, torch.float32), y[k].to(self.device, torch.float32), t).to(self.kind)
        self.net.side = [{m: (blend(KEY.format(n, m, "A")), blend(KEY.format(n, m, "B"))) for m in MODULES} for n in layers]
        self.pick(x)

    def pick(self, half: dict[str, Tensor]) -> None:
        """Which numbers of a gradient are kept: drawn once, as soon as the rank of the adapters is known"""
        if not hasattr(self, "places"):
            layers = self.net.shape.layers
            self.places = places(self.net.shape, len(half[KEY.format(0, MODULES[0], "A")]), self.plan["part"])
            of_layer = [sum(len(self.places[n, m, h]) for m in MODULES for h in "AB") for n in range(layers)]
            self.upper = np.repeat(np.arange(layers) >= layers / 2, of_layer)  # does it belong to the upper half of the layers?

    def kept(self, run: str, s: int) -> np.ndarray:
        """The kept numbers of the adapter after s updates"""
        if (run, s) not in self.numbers:
            x = self.half(run, s)
            self.pick(x)
            some = lambda n, m, h: x[KEY.format(n, m, h)].flatten()[torch.from_numpy(self.places[n, m, h])].float().numpy()
            self.numbers[run, s] = np.concatenate([some(n, m, h) for n in range(self.net.shape.layers) for m in MODULES for h in "AB"])
        return self.numbers[run, s]

    def clock(self, run: str) -> Clock:
        r = self.runs["runs"][run]
        return Clock(np.array(r["rate"]), np.array(r["length"]), 1 / self.plan["part"])

    def texts(self, run: str, a: int) -> dict[str, np.ndarray | list[Tensor]] | None:
        """asks: the different prompts; for every response its tokens, the sampler's log-probabilities, step, prompt (problem), place among
        the 16, asked (which of the asks)"""
        file = self.input / f"texts_{run}_{a}.npz"
        if not file.exists():
            return None
        with np.load(file, allow_pickle=False) as z:
            z = {k: z[k] for k in z.files}
        cut = lambda x, n, kind: [torch.from_numpy(y).to(kind) for y in np.split(z[x], np.cumsum(z[n])[:-1])]
        return z | dict(
            asks=cut("ask", "ask_n", torch.long), says=cut("say", "say_n", torch.long), knowns=cut("known", "say_n", torch.float32)
        )

    def folder(self, run: str, a: int, place: str) -> Path:
        return self.disk / "kept" / f"{run}_{a}_{place}"

    def keep(self, folder: Path, k: int, rows: np.ndarray, **small: np.ndarray) -> None:
        """Results for the responses to the prompt k; the file with the rows comes last, it says that all is there"""
        folder.mkdir(parents=True, exist_ok=True)
        np.savez(folder / f"{k}.npz", **small)
        np.save(folder / "new.npy", rows)
        os.replace(folder / "new.npy", folder / f"{k}.npy")

    def finished(self, run: str, a: int, place: str) -> dict | None:
        """The stored gradients of a stretch, if all are there: batch (tables.py), and in the same order the places of the responses
        penalty: per token (the penalty for leaving the start model without beta, log(p / p_start))"""
        t, folder = self.texts(run, a), self.folder(run, a, place)
        if t is None or not all((folder / f"{k}.npy").exists() for k in range(len(t["asks"]))):
            return None
        asks = range(len(t["asks"]))
        who = np.concatenate([np.flatnonzero(t["asked"] == k) for k in asks])
        words = {int(u): self.runs["runs"][run]["words"][u + 1] for u in np.unique(t["step"])}
        batch = Batch([folder / f"{k}.npy" for k in asks], t["step"][who], t["prompt"][who], words)
        out = dict(batch=batch, place=t["place"][who])
        pulls = []
        for k in asks:
            with np.load(folder / f"{k}.npz", allow_pickle=False) as z:
                if "pull" in z.files:
                    pulls.append((z["pull"], z["penalty"]))
        if pulls:  # the pull of one usual step: per token of the sample, times the tokens with loss, over all tokens
            tokens, *seen = sum(penalty for _, penalty in pulls)
            usual = sum(pull for pull, _ in pulls) / tokens * t["say_n"].sum() / sum(batch.tokens.values())
            batch.pull = (self.plan["pull"][run][0] * usual).astype(np.float32)
            out["penalty"] = np.array(seen) / tokens
        return out
