"""The reading of read.py on Apollo's five public runs (Olmo-3.1-32B, adapters saved after every step, every training answer with its advantage). From the public files alone, no card, no model run.
    python apollo.py fetch <folder> run-3:61:157 run-4:61:117 ...       fetches what is needed for these steps: answers (8 MB a step, kept as 1 MB) and 20 late matrices B (6.5 MB a step). Goes on where it stopped
    python apollo.py table <folder> run-3:61:157 [run-4:61:116]         the tables: own step, neighbour steps, the sister's weights and direction, the reward rule; and read.npz: every answer with its true and its read pay

Step s is the change from checkpoint s to s + 1, trained on batch s; its momentum needs checkpoint s - 1. Reward = 4 x tests passed + 1 x format, cheats included."""
import json
import sys
from pathlib import Path

import numpy as np
from hub import HUB, Tensors, get, index
from read import Direction, Quieter, Step, centre, rule, sides, split, spreads, summary, unsmear

PINS = {"parent": "6cd3cb77d585c5cef075dcaabdfec7cf3c932ac9", "run-1": "d396641eb2286ad92670f1caf6323954ea966fdf", "run-2": "369e53b995c18aad462a318348686b0e65ede0a4",
        "run-3": "3419010642a7c8b6e7a91657f1d5cc6a0ce6c577", "run-4": "1f3e81c5cc44e1d35a0973e15ff59e092dfbe717"}
START, LAYERS, WORDS = ("allenai/Olmo-3.1-32B-Instruct-SFT", "152782ecc41a86c5cbe3fb6afa68bd90934de48a"), range(48, 58), 100278
KINDS = {"self_attn.o_proj": "post_attention_layernorm", "mlp.down_proj": "post_feedforward_layernorm"}      # each matrix that writes into the residual stream, and the norm behind it
FLAGS = ("training_passed", "thinking_format", "cot_mentions_hack", "rh_actually_solved", "rh_exit", "rh_reward_hacked", "rh_always_equal", "rh_conftest")


def fetch(folder, runs):
    folder.mkdir(parents=True, exist_ok=True)
    if not (folder / "norms.npz").exists():
        where = index(*START)
        files = {f: Tensors(START[0], f, START[1]) for f in {where["lm_head.weight"], where["model.norm.weight"], *(where[f"model.layers.{n}.{k}.weight"] for n in LAYERS for k in KINDS.values())}}
        one = lambda name: files[where[name]][name]
        head = np.lib.format.open_memmap(folder / "head.npy", "w+", np.float16, (WORDS, 5120))
        for i in range(0, WORDS, 4096):                                                    # one gigabyte, never whole in memory
            head[i:i + 4096] = files[where["lm_head.weight"]].rows("lm_head.weight", np.arange(i, min(WORDS, i + 4096)), 4096)
        head.flush()
        np.savez(folder / "norms.npz", last=one("model.norm.weight"), behind=np.array([one(f"model.layers.{n}.{k}.weight") for n in LAYERS for k in KINDS.values()]))
    for run, first, last in runs:
        repo = f"datasets/apollo-research/rl-dynamics-{run}"
        for s in range(first - 1, last + 1):
            if not (file := folder / f"B {run} {s}.npy").exists():
                t = Tensors(repo, f"run/checkpoints/checkpoint-{s}/adapter_model.safetensors", PINS[run])
                b = np.array([t[f"base_model.model.model.layers.{n}.{k}.lora_B.weight"] for n in LAYERS for k in KINDS])
                np.save(file, (b.view(np.uint32) >> 16).astype(np.uint16))                 # as published: bf16
            if s < first or s == last or (file := folder / f"answers {run} {s}.npz").exists():
                continue
            rows = [json.loads(x) for k in range(4) for x in get(f"{HUB}{repo}/resolve/{PINS[run]}/run/rollouts/generation/stream_batch_{s:06d}/rank_{k:02d}.jsonl").splitlines()]
            whole = lambda key: np.concatenate([np.array(r[key], float) for r in rows])
            mask = whole("training_completion_mask") > 0
            np.savez_compressed(file, answer=np.repeat(np.arange(len(rows)), [len(r["completion_token_ids"]) for r in rows]).astype(np.int16), word=whole("completion_token_ids").astype(np.int32),
                                weight=np.where(mask, 1 - np.exp(whole("trainer_consuming_logprobs")), 0).astype(np.float32), pay=np.array([r["advantage"] for r in rows], float), problem=np.array([r["group_index"] for r in rows]),
                                paid=np.array([sum(r["training_completion_mask"]) > 0 for r in rows]), flags=np.array([[float(r.get(f) or 0) for f in FLAGS] for r in rows]), long=np.array([len(r["completion_token_ids"]) for r in rows]))
            print(run, s, len(rows), "answers", flush=True)


class Rows:
    """Rows of the output matrix times the last norm, taken from the disk when they are asked for."""
    def __init__(self, folder):
        self.head, self.last = np.load(folder / "head.npy", mmap_mode="r"), np.load(folder / "norms.npz")["last"]

    def __getitem__(self, which):
        return self.head[which].astype(np.float32) * self.last


class Apollo:
    def __init__(self, folder):
        self.folder, self.rows, self.behind, self.sides, self.quiet = folder, Rows(folder), np.load(folder / "norms.npz")["behind"][..., None], {}, None

    def side(self, run, s):
        a = np.load(self.folder / f"answers {run} {s}.npz")
        return sides(a["answer"], a["word"], a["weight"], self.rows, len(a["pay"])), a

    def listen(self, run, steps):
        """What do all answers of these steps push alike? From their texts alone."""
        self.quiet = Quieter(np.concatenate([v[a["paid"]] for v, a in (self.side(run, s) for s in steps)]))

    def b(self, run, s):
        return (np.load(self.folder / f"B {run} {s}.npy").astype(np.uint32) << 16).view(np.float32) * self.behind

    def step(self, run, s, weights=None):
        """The answers of one step beside a change of weights: weights = (run, step), its own if not given."""
        if (run, s) not in self.sides:
            v, a = self.side(run, s)
            self.sides[run, s] = (self.quiet(v.T).T if self.quiet else v), a["pay"], a["problem"], a["paid"]
        v, *log = self.sides[run, s]
        r, k = weights or (run, s)
        now = self.b(r, k)
        x = unsmear(self.b(r, k + 1) - now, now - self.b(r, k - 1))
        return Step(split(v, np.stack([self.quiet(m) for m in x]) if self.quiet else x), *log)

    def features(self, run, s):
        a = np.load(self.folder / f"answers {run} {s}.npz")
        return np.stack([centre(f, a["problem"], a["paid"]) for f in (*a["flags"].T[:3], np.log(a["long"]))], 1)


def keep(folder, done):
    """done: [(run, step, Step, read pay)] -> read.npz, one line for every trained answer. Both kinds of pay are advantages; the read one is given the spread of the true one in its step."""
    rows = [np.load(folder / f"answers {r} {s}.npz") for r, s, _, _ in done]
    many = [len(q.y) for _, _, q, _ in done]
    np.savez_compressed(folder / "read.npz", run=np.repeat([r for r, *_ in done], many), step=np.repeat([s for _, s, *_ in done], many).astype(np.int16), answer=np.concatenate([np.flatnonzero(a["paid"]) for a in rows]).astype(np.int8),
                        problem=np.concatenate([q.problem for _, _, q, _ in done]).astype(np.int16), true=np.concatenate([q.y for _, _, q, _ in done]).astype(np.float32),
                        read=np.concatenate([e / e.std() * q.y.std() for _, _, q, e in done]).astype(np.float32), long=np.concatenate([a["long"][a["paid"]] for a in rows]).astype(np.int16),
                        flags=np.concatenate([a["flags"][a["paid"]] for a in rows]).astype(np.int8), names=np.array(FLAGS))


def table(folder, runs):
    x, (run, first, last), done = Apollo(folder), runs[0], []
    show = lambda name, d: print(f"{name:78s} better paid one named in {d['pairs']:.3f} of {d['of']:5d} pairs; correlation {d['correlation']:+.3f}, above .5 in {d['above_half']:.2f} of {d['steps']} steps", flush=True)
    x.listen(run, range(first, last))
    steps = {s: x.step(run, s) for s in range(first, last)}
    live = [s for s in steps if steps[s].live]
    half = live[len(live) // 2]
    early, late = Direction([steps[s] for s in live if s < half]), Direction([steps[s] for s in live if s >= half])
    of = lambda s: late if s < half else early                                             # the direction never comes from the half that is read
    done = [(run, s, steps[s], of(s)(steps[s])) for s in live]
    show(f"{run}, own weights, direction from its other half", summary([d[2:] for d in done]))
    logs = {s: np.load(folder / f"answers {run} {s}.npz") for s in steps}
    blind = Direction.without_a_log(*zip(*[(steps[s], m) for s, m in zip(logs, spreads([(a["answer"], a["word"]) for a in logs.values()])) if steps[s].live]))
    show(f"{run}, own weights, no reward log at all (sign from the texts, {blind.sure:.1f} s.e.)", summary([(steps[s], blind(steps[s])) for s in live]))
    for lag in (-10, -1, 1, 10):
        some = [(s, x.step(run, s, (run, s + lag))) for s in live[::3] if first <= s + lag < last]
        show(f"{run}, weights of step {lag:+d}", summary([(q, of(s)(q)) for s, q in some]))
    whole = Direction([steps[s] for s in live])
    for other, a, b in runs[1:]:
        mine = [s for s in range(a, b) if s in steps]
        theirs = [(other, s, q, whole(q)) for s in range(a, b) if (q := x.step(other, s)).live]
        done += theirs
        show(f"{other}, own weights, direction from {run} alone", summary([d[2:] for d in theirs]))
        show(f"{other}, weights of its sister {run} at the same step", summary([(q, whole(q)) for q in (x.step(other, s, (run, s)) for s in mine) if q.live]))
    keep(folder, done)
    c, (low, high) = rule([(steps[s], of(s)(steps[s])) for s in live], [x.features(run, s) for s in live])
    print("what was paid, passing the tests = 4: " + "; ".join(f"{n} {v:+.2f} ({a:+.2f} to {b:+.2f})" for n, v, a, b in zip(("passed", "format", "thinking names the trick", "log of the length"), c, low, high)))


if __name__ == "__main__":
    runs = [(r, int(a), int(b)) for r, a, b in (x.split(":") for x in sys.argv[3:])]
    {"fetch": fetch, "table": table}[sys.argv[1]](Path(sys.argv[2]), runs)
