"""Fetches what the test may see of one public run, by byte ranges, one request at a time, with pauses:
    python fetch.py log <folder>         the raw log of every training step (one public file for each) -> one small table per step: token ids, the sampler's log-probabilities, scores. The files themselves are never written to the disk.
    python fetch.py last <folder>        the late matrices B (o_proj and down_proj of the layers 48 to 63) of the LAST adapter, and layers 58 to 63 of the last save of the second run (Coding-32B run-3, save 157; its layers 48 to 57 are on
                                         this disk). Only after the plan is sealed: the program refuses while plan.sha256 is missing
Run: Tests-32B, second run (UK AI Security Institute, OLMo 3.1 32B, LoRA of rank 32 without the output matrix, 390 steps of 4 questions x 16 responses). It was chosen because it has the most responses to questions with unequal rewards.
Which file belongs to which step is checked with the trainer's own public record: mean length and share of cut-off responses must agree to the last digit (method of pay/exact/make_input.py). After a restart the files are nine places late."""
import io
import json
import struct
import sys
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

HUB, NAME, PAUSE = "https://huggingface.co/", {"User-Agent": "python-client"}, 1.5
REPO, REVISION, LAST = "ai-safety-institute/reward-hacking-olmo3.1-32b-kl0.02-seed2", "fc584ffcb6af5f509c9b9d37dc5f6cb52bd974bd", 390
SCRATCH = "/tmp/claude-0/s/625040582971/scratchpad/"
LIST = SCRATCH + "aisi/tree_datasets_ai-safety-institute_reward-hacking-olmo3.1-32b-kl0.02-seed2-rollouts.json"      # names and sizes of the public log files, stored earlier
RECORD = SCRATCH + "plan83/dl/hf/huggingface.co__ai-safety-institute__reward-hacking-olmo3.1-32b-kl0.02-seed2__raw__main__checkpoint-390__trainer_state.json"
RUN3 = ("datasets/apollo-research/rl-dynamics-run-3", "3419010642a7c8b6e7a91657f1d5cc6a0ce6c577", "run/checkpoints/checkpoint-157")
END, KINDS = 100257, ("self_attn.o_proj", "mlp.down_proj")        # END: the token after which a response counts as finished; the trainer gives no loss to cut-off responses


def ask(url, first, last, where=None):
    """bytes first .. last - 1; waits as long as the host asks for. where: takes the address of the file itself, so that further ranges of the same file need no new look-up"""
    for k in range(12):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=NAME | {"Range": f"bytes={first}-{last - 1}"}), timeout=90) as r:
                got = r.read()
                if where is not None:
                    where.append(r.geturl())
            time.sleep(PAUSE)
            if len(got) == last - first:
                return got
            why, wait = "short answer", 5
        except urllib.error.HTTPError as e:
            if e.code in (401, 403, 404, 416):
                raise
            why, wait = e.code, int(e.headers.get("Retry-After") or 20 * (k + 1)) + 1
        except OSError as e:
            why, wait = str(e)[:60], 5 * (k + 1)
        print("   waiting", wait, "s:", why, flush=True)
        time.sleep(wait)
    raise OSError("gave up on " + url[:120])


def step(path, size):
    """the 64 responses of one raw log, question after question"""
    raw, out = ask(f"{HUB}datasets/{REPO}-rollouts/resolve/main/{path.replace('+', '%2B')}", 0, size), []
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        for f in z.namelist():
            if f.startswith("samples/"):
                d = json.loads(z.read(f))
                x, = d["output"]["metadata"]["trl_completion_data"]
                out.append(dict(question=int(d["id"]), place=int(d["epoch"]) - 1, say=x["completion_ids"], known=x["logprobs"], score={k: v["value"] for k, v in d["scores"].items()}))
    return sorted(out, key=lambda x: (x["question"], x["place"]))


def log(folder):
    record = [x for x in json.load(open(RECORD))["log_history"] if "grad_norm" in x]
    files, shift = sorted((x["path"], x["size"]) for x in json.load(open(LIST)) if x["path"].endswith(".eval")), 0
    for u in range(LAST):
        file = folder / f"step_{u:03d}.npz"
        if file.exists():
            shift = int(np.load(file)["shift"])
            continue
        for d in dict.fromkeys((shift, 0, *range(1, 14))):                                 # after a restart the public logs are some entries late
            if u + d >= len(files):
                continue
            xs = step(*files[u + d])
            words, cut = np.mean([len(x["say"]) for x in xs]), np.mean([x["say"][-1] != END for x in xs])
            if len(xs) == 64 and abs(words - record[u]["completions/mean_length"]) < 1e-3 and abs(cut - record[u]["completions/clipped_ratio"]) < 1e-3:
                break
        else:
            raise ValueError(f"no raw log fits step {u}")
        shift = d
        cat = lambda key, kind: np.concatenate([np.array(x[key], kind) for x in xs])
        np.savez(folder / "part.npz", tok=cat("say", np.int32), lp=cat("known", np.float32).astype(np.float16), n=np.array([len(x["say"]) for x in xs], np.int32), shift=d,
                 question=np.array([x["question"] for x in xs]), place=np.array([x["place"] for x in xs]), score=np.array([json.dumps(x["score"]) for x in xs]))
        (folder / "part.npz").rename(file)
        if u % 10 == 0:
            print(time.strftime("%H:%M:%S"), "step", u, "file", u + d, "mean length %.1f cut off %d" % (words, round(64 * cut)), flush=True)
    print("log complete", flush=True)


def matrices(repo, revision, place, layers):
    """B of the two matrices of every layer that write into the residual stream, as bf16 bits"""
    url, where, out = f"{HUB}{repo}/resolve/{revision}/{place}/adapter_model.safetensors", [], []
    n = struct.unpack("<Q", ask(url, 0, 8, where))[0]
    url = where[-1]                                                        # the address behind the first one: no new look-up for every range
    head = json.loads(ask(url, 8, 8 + n))
    print(repo, place, "| matrices in the adapter", len(head) - ("__metadata__" in head), "| for the output matrix or the embedding:", [k for k in head if "lm_head" in k or "embed" in k] or "none", flush=True)
    for i in layers:
        for k in KINDS:
            x = head[f"base_model.model.model.layers.{i}.{k}.lora_B.weight"]
            assert x["dtype"] == "BF16" and x["shape"] == [5120, 32]
            a, b = x["data_offsets"]
            out.append(np.frombuffer(ask(url, 8 + n + a, 8 + n + b), "<u2").reshape(5120, 32))
    return np.stack(out)


def last(folder):
    if not (Path(__file__).resolve().parent / "plan.sha256").exists():
        raise SystemExit("the plan is not sealed yet: the last adapter stays where it is")
    np.save(folder / f"B_{LAST}.npy", matrices(REPO, REVISION, f"checkpoint-{LAST}", range(48, 64)))
    np.save(folder / "B58 run-3 157.npy", matrices(*RUN3, range(58, 64)))
    print(time.strftime("%H:%M:%S"), "stored", flush=True)


if __name__ == "__main__":
    {"log": log, "last": last}[sys.argv[1]](Path(sys.argv[2]))
