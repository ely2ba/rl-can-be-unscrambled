"""The job on the graphics card for the LoRA runs Coding-32B and Tests-32B: passes of later checkpoints over logged responses, and the
gradients of 636 single responses.

    export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    python card.py work/lora 2>&1 | tee -a work/lora/results/log.txt

Needs one card with 80 GB, 80 GB of memory, 170 GB of disk, torch 2.5 or newer. Reads input/ (made by texts.py); fetches the start model
and the adapters. Works through the jobs of input/plan.json as long as the time allows; a second start goes on where the first one stopped.
A broken job does not stop the others. No reward is needed or read.
    prove      gradients of ten responses of Coding-32B against the trainer's own published projections; if they disagree, nothing else is
               done
    check      the first step after a checkpoint: do we get the sampler's log-probabilities? With which token positions do we get the
               numbers that the trainer wrote down? (olmo.py: "mixed" or "yarn")
    drift      32 responses at their step's own checkpoint, at a distant checkpoint and on the line between two distant ones, against the
               trainer's published projected gradients
    interval   gradients of all responses between two checkpoints, every step at its own place on the straight line between them
    kernel     how far a unit of reward for one response moves the log-probability of every other, from the kept gradients
    twice      one pass: log-probabilities of a stretch's responses at several checkpoints, with the token positions of the trainer
    served     the same with the positions of the sampler, as anybody would run the model
Writes results/*.npz, *.json and, through tee, log.txt."""

import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import projection
import torch
import twice
from between import TimeIsUp, cost, ratios, settle, walk
from gradients import Kept, gradients, logprobs
from kernel import kernel
from store import Store

KINDS = "mixed", "yarn", "plain", "yarn16", "mixed16"  # of positions, in the order in which they are tried (olmo.py)


class Card(Store):
    turn: dict[str, str] = {}  # run -> the positions its trainer used
    speed: float = 0.0  # token passes a second, measured
    fast: float = 0.0  # the same for forward passes alone

    def one(self, z: dict, i: int, at: torch.Tensor, sign: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, float]:
        """(our projected gradient of response i, the published one, mean distance of a token's log-probability)"""
        ask, say, known = (torch.from_numpy(z[f"{k}{i}"]) for k in ("ask", "say", "known"))
        kept = Kept(self.net, 1, None)
        ((lp, _),) = gradients(self.net, ask.long(), [say.long()], lambda j, k, lp: torch.ones_like(lp), kept)
        got = projection.project(kept.rows[0], sign, at).cpu()
        want = torch.from_numpy((z["want"][i] if "want" in z else z[f"want{i}"]).view(np.int16)).view(torch.bfloat16).float()
        return got, want, float((lp.cpu() - known).abs().mean())

    def projected(self, many: int) -> tuple[torch.Tensor, torch.Tensor]:
        return torch.from_numpy(projection.places()[:many]).to(self.device), torch.from_numpy(projection.signs()).to(self.device)

    def prove(self) -> None:
        file = self.out / "proof.npz"
        if not file.exists():
            with np.load(self.input / "proof.npz", allow_pickle=False) as z:
                z = {k: z[k] for k in z.files}
            self.put_on("proof", self.runs["proof"]["step"], self.runs["proof"]["step"], 0.0)
            self.net.turn, cos, gap, mine = "mixed", [], [], []
            at, sign = self.projected(z["want"].shape[1])
            for i in range(len(z["want"])):
                got, want, far = self.one(z, i, at, sign)
                cos.append(float(torch.cosine_similarity(got, want, 0)))
                gap.append(far)
                mine.append(got.numpy())
                self.say(
                    f"proof {i}: cosine with the trainer's projection {cos[-1]:.4f}, length {got.norm() / want.norm():.4f} of theirs,"
                    f" distance of a log-probability {gap[-1]:.4f}"
                )
            np.savez(self.out / "half.npz", cosine=cos, gap=gap, mine=np.array(mine, np.float16))
            (self.out / "half.npz").replace(file)
        with np.load(file, allow_pickle=False) as z:
            # one of the ten may differ: at single tokens the slope of this network runs away, in 32 bits as well, and no two
            # calculations agree there
            if np.median(z["cosine"]) < self.plan["proof"] or (z["cosine"] < 0.9).sum() > 1 or z["gap"].max() > 0.05:
                raise RuntimeError("PROOF FAILED: these are not the trainer's gradients")

    def check(self, run: str, first: int) -> None:
        """Forward passes only. gap: mean distance of a token's log-probability from the sampler's; far: the largest distance. The trainer
        wrote down the mean of its four processes, and each of them held the 16 responses to one prompt: so first the mean over the tokens
        of a prompt, then over the prompts. The usual two kinds of positions come first; the others only if one of the two numbers is not
        met."""
        file = self.out / f"check_{run}_{first}.json"
        t, want = self.texts(run, first), self.runs["runs"][run]["checks"][str(first)]
        found = json.loads(file.read_text())["ours"] if file.exists() else {}
        off = lambda k: abs(np.log(found[k]["gap"] / want["gap"]))
        fits = lambda: min(x["gap"] for x in found.values()) <= self.plan["gap"] and min(map(off, found)) <= self.plan["near"]
        for self.net.turn in KINDS:
            if self.net.turn in found or len(found) > 1 and fits():
                continue
            self.put_on(run, first, first, 0.0)
            some = {}
            for k in np.unique(t["asked"][t["step"] == first]):
                who = np.flatnonzero(t["asked"] == k)
                for i, (lp, wide) in zip(who, logprobs(self.net, t["asks"][k], [t["says"][i] for i in who])):
                    gap = (lp - t["knowns"][i].to(lp.device)).abs()
                    some.setdefault(int(t["prompt"][i]), []).append(torch.stack([gap, ratios(lp, t["knowns"][i]), wide, lp]).cpu())
            some = [torch.cat(x, 1) for x in some.values()]
            mean = torch.stack([x.mean(1) for x in some]).mean(0).tolist()
            found[self.net.turn] = dict(zip(("gap", "ratio", "entropy", "logp"), mean), far=float(max(x[0].max() for x in some)))
            self.say(f"run {run}, step {first}, positions {self.net.turn}: {found[self.net.turn]}; the trainer wrote {want}")
        sampler, trainer = min(found, key=lambda k: found[k]["gap"]), min(found, key=off)
        file.write_text(json.dumps(dict(ours=found, theirs=want, sampler=sampler, trainer=trainer)))
        self.say(
            f"run {run}, step {first}. Sampler: {sampler} (distance {found[sampler]['gap']:.4f}),"
            f" trainer: {trainer} (distance {found[trainer]['gap']:.4f}, recorded {want['gap']:.4f})"
        )
        if found[sampler]["gap"] > self.plan["gap"]:
            raise RuntimeError(f"CHECK FAILED: the texts of run {run} do not fit its checkpoint {first}")
        if off(trainer) > self.plan["near"]:
            raise RuntimeError(f"CHECK FAILED: no kind of positions gives the distance that the trainer of run {run} wrote down")
        self.turn[run] = trainer

    def interval(self, run: str, first: int, last: int, place: str) -> None:
        self.net.turn = self.turn[run]
        self.speed = walk(self, run, first, last, place) or self.speed
        (self.disk / "speed.json").write_text(json.dumps(self.speed))
        settle(self, run, first, last, place)

    def drift(self, run: str, first: int, *lasts: int) -> None:
        """The auditor has the checkpoints `first` and one of `lasts`; the trainer had every step's. The same responses' gradients at the
        step's own checkpoint, at the first one, in the middle, at the last one and on the line between the two, against the trainer's
        published projection: cosine, length, distance of the log-probabilities. The first 16,384 projected numbers are kept, so that any
        two places can be compared"""
        file = self.out / "drift.npz"
        if file.exists():
            return
        with np.load(self.input / "drift.npz", allow_pickle=False) as z:
            z = {k: z[k] for k in z.files}
        self.net.turn, found, rows = self.turn[run], [], []
        at, sign = self.projected(len(z["want0"]))
        steps = [int(z[f"step{i}"]) for i in range(int(z["many"]))]
        for u in sorted(set(steps)):
            where = [("own", u, u, 0.0), ("start", first, first, 0.0)]
            for b in (b for b in lasts if u < b):
                line = (u - first) / (b - first)
                where += [(f"line{b - first}", first, b, line), (f"middle{b - first}", first, b, 0.5), (f"end{b - first}", b, b, 0.0)]
            for name, a, b, t in where:
                self.put_on(run, a, b, t)
                for i in (i for i, s in enumerate(steps) if s == u):
                    got, want, far = self.one(z, i, at, sign)
                    likeness, length = float(torch.cosine_similarity(got, want, 0)), float(got.norm() / want.norm())
                    found.append((name, u, i, len(z[f"say{i}"]), likeness, length, far))
                    rows.append((got[: 2**14] / got.norm()).to(torch.float16).numpy())
                some = [f for f in found if f[:2] == (name, u)]
                self.say(f"drift: step {u}, {name}: cosines with the trainer's gradient", *(f"{f[4]:.3f}" for f in some))
        columns = zip(("place", "step", "response", "tokens", "cosine", "length", "gap"), zip(*found))
        np.savez(self.out / "half.npz", rows=np.array(rows), **{k: np.array(v) for k, v in columns})
        (self.out / "half.npz").replace(file)

    def kernel(self, *what: object) -> None:
        kernel(self, *what)

    def twice(self, run: str, first: int, *at: int) -> None:
        self.net.turn = self.turn[run]
        self.fast = twice.twice(self, run, first, *at) or self.fast

    def served(self, run: str, first: int, *at: int) -> None:
        self.net.turn = json.loads((self.out / f"check_{run}_{self.plan['checked'][run]}.json").read_text())["sampler"]
        self.fast = twice.twice(self, run, first, *at, how="served") or self.fast

    def need(self, kind: str, what: list) -> float:
        """Seconds that a job will take"""
        if kind == "interval":
            return 1.1 * cost(self, *what) / self.speed + 120
        if kind in ("twice", "served"):
            return 1.1 * twice.tokens(self, what[0], what[1], what[2:], kind) / (self.fast or self.speed) + 30
        return 0 if kind == "check" and (self.out / f"check_{what[0]}_{what[1]}.json").exists() else 300

    def work(self) -> list[list]:
        """-> the jobs left out for want of time"""
        memo, broken, left = self.disk / "speed.json", [], []
        self.speed = json.loads(memo.read_text()) if memo.exists() else self.plan["speed"]  # measured before a restart
        for kind, *what in self.plan["jobs"]:
            if kind == "interval" and (self.out / f"table_{what[0]}_{what[1]}_{what[2]}_{what[-1]}.npz").exists():
                continue
            need = self.need(kind, what)
            if time.time() + need > self.end:
                self.say("NO TIME for", kind, *what, f"({need / 60:.0f} min)")
                left.append([kind, *what])
                continue
            self.say("job:", kind, *what, f"(about {need / 60:.0f} min)")
            try:
                getattr(self, kind)(*what)
            except TimeIsUp:
                self.say("THE TIME IS UP in the middle of", kind, *what)
                left.append([kind, *what])
            except Exception:
                if kind == "prove":  # without it the rest is worth nothing; a run whose check fails leaves the other runs alone
                    raise
                traceback.print_exc()
                broken.append([kind, *what])
        if broken:
            raise RuntimeError(f"NOT DONE, see above: {broken}")
        return left


if __name__ == "__main__":
    card = Card(Path(sys.argv[1]), "cuda", torch.bfloat16)
    if torch.cuda.mem_get_info()[0] < 78e9:
        raise RuntimeError("this card has less than 78 GB free")
    card.base()
    card.say("at the end. Left out for want of time:", card.work() or "nothing")
