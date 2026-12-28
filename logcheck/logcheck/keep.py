"""What a trainer writes down while it trains, so that the run can be audited later (Table 12).

    keeper = Keeper("audit")
    keeper.response(step, prompt, response)      # every generated response, used or not
    keeper.checkpoint(step, embedding, output)   # at every checkpoint, if all weights are trained
    keeper.lora(step, factor)                    # after every step, with LoRA: B of one late matrix

No call raises into the training loop: a failure becomes a warning in Python's log, and training
goes on. Matrices may be numpy arrays or torch tensors on any device. They are read in blocks of
rows; between two checkpoints only two numbers per row are held, on disk. Needs numpy only.
"""
from __future__ import annotations

import functools
import hashlib
import logging
import secrets
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .rows import (RowChange, as_numpy, blocks, projections, reading_direction, row_hashes,
                   to_bf16)

EARLY_STEPS = 5           # with LoRA, so many steps wait in memory until the direction is known
log = logging.getLogger("logcheck")


def commit(prompt: Any, response: Any, salt: str | None = None) -> tuple[str, str]:
    """(hash, salt) of a response, both as hexadecimal text.

    prompt, response: token ids or text. The hash fixes both and reveals nothing about them while
    the salt is secret. Publish the hash at once; hand over text and salt when an auditor asks.
    """
    salt = salt or secrets.token_hex(16)
    digest = hashlib.sha256(bytes.fromhex(salt))
    for part in (prompt, response):
        text = isinstance(part, str)
        data = part.encode() if text else as_ids(part).tobytes()
        digest.update((b"text" if text else b"ids") + len(data).to_bytes(8, "little") + data)
    return digest.hexdigest(), salt


def belongs(prompt: Any, response: Any, salt: str, digest: str) -> bool:
    """For the auditor: are this the prompt and the response for which the hash was published?"""
    return commit(prompt, response, salt)[0] == digest


def as_ids(tokens: Any) -> np.ndarray:
    """Token ids (list, numpy array or torch tensor) as a flat array of 64-bit numbers"""
    ids = np.asarray(tokens.detach().cpu().numpy() if hasattr(tokens, "detach") else tokens)
    if ids.size and not np.issubdtype(ids.dtype, np.integer):
        raise ValueError("token ids must be whole numbers")
    return ids.astype("<i8").ravel()


def guarded(method: Callable) -> Callable:
    """A failure is written to the log; the training loop never sees it."""
    @functools.wraps(method)
    def call(self, *args, **kwargs):
        try:
            return method(self, *args, **kwargs)
        except Exception as error:
            log.warning("logcheck: %s failed, training goes on: %r", method.__name__, error)
            return None
    return call


class Keeper:
    """Writes the small files of an auditable run into a folder. A restarted job goes on in it."""

    @guarded
    def __init__(self, folder: str | Path, direction: Any = None):
        """direction: [d] reading direction of the output matrix (rows.reading_direction) if known.
        If not, it is found at the second checkpoint; a copy of the first matrix waits on disk."""
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        (self.folder / "salts.txt").touch(mode=0o600)
        self.uses = np.zeros(1, int)                 # how often each token was generated
        self.factors: list[tuple[int, np.ndarray]] = []
        self.early: list[tuple[int, np.ndarray]] = []
        stored = self.folder / "direction.npy"
        if direction is not None:
            np.save(stored, as_numpy(direction))
        self.direction = np.load(stored) if stored.exists() else None

    @guarded
    def response(self, step: int, prompt: Any, response: Any) -> str:
        """Commits to one generated response (token ids), also if it is thrown away afterwards.

        Returns the hash; write it into your own log beside the response. hashes.txt has to leave
        your hands at once, for example by publishing its SHA-256 after every step. salts.txt stays
        secret until an auditor asks for a text.
        """
        digest, salt = commit(prompt, response)
        ids = as_ids(response)
        with open(self.folder / "salts.txt", "a") as file:
            file.write(f"{digest} {salt}\n")
        with open(self.folder / "hashes.txt", "a") as file:
            file.write(f"{step} {digest}\n")
        self.uses = np.pad(self.uses, (0, max(0, ids.max(initial=0) + 1 - len(self.uses))))
        np.add.at(self.uses, ids, 1)
        return digest

    @guarded
    def checkpoint(self, step: int, embedding: Any, output: Any,
                   uses: np.ndarray | None = None) -> None:
        """One bit per token for each of the two large matrices: 38 kB for 152,000 tokens.

        embedding, output: [V, d] input embedding and output matrix, as saved in this checkpoint
        uses: [V] how often each token was generated so far. Needed only once, at the second
              checkpoint, and only if response() is called in another process

        A job that restarts from a checkpoint calls this again for the checkpoint it has loaded.
        """
        now, copy = dict(step=step, hashes=row_hashes(embedding)), self.folder / "first_output.npy"
        states = sorted(f for f in self.folder.glob("state_*.npz") if int(f.stem[6:]) < step)
        before = dict(np.load(states[-1])) if states else {}
        if self.direction is None and before and copy.exists():
            first = np.load(copy, mmap_mode="r")
            uses = np.asarray(self.uses if uses is None else uses)[:len(first)]
            uses = np.pad(uses, (0, len(first) - len(uses)))
            try:
                self.direction = reading_direction(first, output, uses)
                before["projections"] = projections(first, self.direction)
                np.save(self.folder / "direction.npy", self.direction)
            except ValueError as error:
                log.warning("logcheck: no reading direction at step %s: %s", step, error)
        if self.direction is None:                   # this matrix waits for the next checkpoint
            stored = np.lib.format.open_memmap(copy, "w+", np.uint16, tuple(output.shape))
            for start, block in blocks(output):
                stored[start:start + len(block)] = to_bf16(block)
        else:
            now["projections"] = projections(output, self.direction)
            copy.unlink(missing_ok=True)
        if before:
            known = "projections" in now and "projections" in before
            up = now["projections"] > before["projections"] if known else np.zeros(0, bool)
            np.savez(self.folder / f"bits_{step:08d}.npz", since=before["step"], up=np.packbits(up),
                     rows=len(now["hashes"]),
                     changed=np.packbits(now["hashes"] != before["hashes"]))
        np.savez(self.folder / f"state_{step:08d}.npz", **now)
        for old in states[:-2]:                      # 2 MB each; the last ones serve a restart
            old.unlink()

    @guarded
    def lora(self, step: int, factor: Any, beta1: float = 0.9) -> None:
        """The signs of what one step did to a late matrix: 640 bytes for 5,120 outputs.

        factor: [d, r] factor B of one matrix that writes into the residual stream (down_proj or
                o_proj of one of the last layers; always the same), after the update of this step
        beta1:  momentum of Adam, which is taken off
        """
        self.factors = (self.factors + [(step, np.array(as_numpy(factor)))])[-3:]
        if [s for s, _ in self.factors] != [step - 2, step - 1, step]:
            return                                   # it takes three neighbouring steps
        start, last, now = (b for _, b in self.factors)
        self.early.append((step, now - last - beta1 * (last - start)))
        stored = self.folder / "lora.npz"
        if not stored.exists():
            if len(self.early) < EARLY_STEPS:
                return
            square = sum(change.T @ change for _, change in self.early)
            np.savez(stored, direction=np.linalg.eigh(square)[1][:, -1], outputs=len(now))
        direction = np.load(stored)["direction"]
        with open(self.folder / "signs.bin", "ab") as file:
            for s, change in self.early:
                bits = np.packbits(change @ direction > 0)
                file.write(int(s).to_bytes(8, "little") + bits.tobytes())
        self.early = []


@dataclass
class Bits:
    """What happened to the rows of the two matrices since checkpoint `since`.

    changed: [V] bool, the row of the input embedding changed
    output:  movement of the rows of the output matrix, one bit each; None without a direction
    """
    since: int
    changed: np.ndarray
    output: RowChange | None


def load_bits(file: str | Path) -> Bits:
    """Reads bits_<step>.npz, for check.trained, check.missing and read.read_full."""
    kept = np.load(file, allow_pickle=False)
    changed, up = (np.unpackbits(kept[name])[:int(kept["rows"])].astype(bool)
                   for name in ("changed", "up"))
    return Bits(int(kept["since"]), changed, RowChange(up) if len(up) else None)


def load_signs(folder: str | Path) -> dict[int, np.ndarray]:
    """{step: [d] bool} from the signs of a LoRA run, for read.read_lora"""
    outputs = int(np.load(Path(folder) / "lora.npz", allow_pickle=False)["outputs"])
    kind = np.dtype([("step", "<i8"), ("bits", "u1", ((outputs + 7) // 8,))])
    return {int(entry["step"]): np.unpackbits(entry["bits"], count=outputs).astype(bool)
            for entry in np.fromfile(Path(folder) / "signs.bin", kind)}
