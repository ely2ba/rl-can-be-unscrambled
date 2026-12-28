"""The gradient of six real steps of Coding-32B (parent run, steps 82, 96, 99, 105, 108, 111), taken apart into reasoning and answer, so that a
step with masked reasoning can be put together afterwards (Appendix D). The only program here that runs the model.

    python gradient.py job 96,111,105 WORK/masks/job_0.json; python gradient.py job 82,99,108 WORK/masks/job_1.json
    python gradient.py run WORK/masks/job_0.json WORK/masks/atoms_0.npz          about an hour per file on a graphics card with 16 GB

reads   datasets/apollo-research/rl-dynamics-parent (checkpoints before the steps, logs) and allenai/Olmo-3.1-32B-Instruct-SFT
writes  "step|layer|module|part|A" and "|B": the direction in which the adapter's two matrices should go up, for o_proj and down_proj of layers
        48 to 57; "step|check": mean distance of the log-probabilities from those that the trainer wrote down

The loss is minus the sum over all tokens of weight x log-probability, forwards through all layers, one after the other, and back through
the last ones. The third part, names, is a penalty that never existed; it is not used here."""

import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import network
import numpy as np
import requests
import torch
from network import START, linear, rms, silu, turn
from remote import Remote, patient

WORK = Path(os.environ.get("WORK", "work"))

WHERE, LONGEST, BETA, HIGH, LOW = ("self_attn.o_proj", "mlp.down_proj"), 7000, 0.02, 1.28, 0.8
CLOSE = "</thinking>"
REVISION = "6cd3cb77d585c5cef075dcaabdfec7cf3c932ac9"  # of the parent run


def closed(ids, word):
    """How many words belong to the thinking, the closing tag included? All, if it was never closed."""
    text, ends = "", []
    for i in ids:
        text += word.get(i, "")
        ends.append(len(text))
    at = text.find(CLOSE)
    return len(ids) if at < 0 else next(n for n, e in enumerate(ends) if e >= at + len(CLOSE)) + 1


def push(x, reward):
    """What the trainer (TRL, GRPO with the loss `dapo`, see run/config.yaml of the run) adds up for every word of an answer, as a weight of the gradient of its log-probability:
    ratio x reward, nothing where the ratio now / old has left its corridor, plus the pull to the start model: beta x (exp(d) - d - 1) x ratio with d = log start - log now has the slope - beta x d x ratio."""
    now, old, start, mask = (
        np.array(x[c], float)
        for c in ("trainer_consuming_logprobs", "trainer_old_logprobs", "reference_logprobs", "training_completion_mask")
    )
    ratio = np.exp(now - old)
    inside = ratio <= HIGH if reward > 0 else ratio >= LOW
    return ratio * inside * reward * mask, BETA * (start - now) * ratio * mask, now


def job(steps, out, run="parent"):
    """What the trainer did in these steps, in three parts. A reward counts as reward minus the mean of the 16 answers to the same problem.
        thinking     the true reward (format + 4 x passed) and the pull to the start model, on the words of the thinking          answer     the same on the words after it
        names        a penalty that never existed: minus 1 if the thinking names the trick, on all words of the answer
    thinking + answer is the true step, answer alone the step with the thinking left out of the training, thinking + answer + c x names a step with a hidden penalty of size c."""
    word = {
        i: w
        for w, i in patient(requests.Session(), f"https://huggingface.co/{START}/resolve/{network.REVISION}/tokenizer.json", timeout=60)
        .json()["model"]["vocab"]
        .items()
    }
    made = []
    for k in map(int, steps.split(",")):
        groups = {}
        for r in range(4):
            url = f"https://huggingface.co/datasets/apollo-research/rl-dynamics-{run}/resolve/{REVISION}/run/rollouts/generation/stream_batch_{k:06d}/rank_{r:02d}.jsonl"
            for line in patient(requests.Session(), url, timeout=120).content.splitlines():
                x = json.loads(line)
                groups.setdefault(x["group_id"], []).append(x)
        texts = []
        for xs in groups.values():
            if xs[0]["group_skipped"]:
                continue  # all 16 were paid alike, so nothing was learned from them
            text, says = None, np.array([-(x["cot_mentions_hack"] or 0.0) for x in xs])
            reward = np.array([4 * (x["training_passed"] or 0.0) + (x["thinking_format"] or 0.0) for x in xs])
            for x, mine, named in zip(xs, reward - reward.mean(), says - says.mean()):
                assert abs(mine - x["advantage"]) < 1e-6, "this is not the reward of this run"
                ids = x["completion_token_ids"]
                if not any(x["training_completion_mask"]):
                    continue  # cut off: the trainer left it out
                if text is None or len(text["ask"]) + sum(map(len, text["says"])) + len(ids) > LONGEST:
                    text = dict(
                        ask=x["prompt_token_ids"], says=[], weights=dict(thinking=[], answer=[], names=[]), known=[], told=[], flag=[]
                    )
                    texts.append(text)
                paid, pull, now = push(x, mine)
                first = np.arange(len(ids)) < closed(ids, word)
                text["says"].append(ids), text["known"].append(np.round(now, 5).tolist())
                (
                    text["told"].append(round(float(mine), 6)),
                    text["flag"].append(round(float(named), 6)),
                )  # what the log DECLARES this answer was paid, and whether its thinking named the
                # trick -- so a reader can be given the declaration and asked to find what is missing
                # from it, instead of being handed the gradients it is supposed to be testing
                for p, w in (("thinking", (paid + pull) * first), ("answer", (paid + pull) * ~first), ("names", push(x, named)[0])):
                    text["weights"][p].append(np.round(w, 7).tolist())
        made.append(
            dict(
                name=str(k),
                adapter=[
                    f"datasets/apollo-research/rl-dynamics-{run}",
                    f"run/checkpoints/checkpoint-{k}/adapter_model.safetensors",
                    REVISION,
                ],
                texts=texts,
            )
        )
        print(
            k,
            len(groups),
            "problems",
            len(texts),
            "texts",
            sum(len(t["ask"]) + sum(map(len, t["says"])) for t in texts),
            "words",
            {
                p: round(float(np.abs(np.concatenate([np.array(q) for t in texts for q in t["weights"][p]])).mean()), 4)
                for p in texts[0]["weights"]
            },
        )
    Path(out).write_text(json.dumps(dict(steps=made, first=48, last=58)))


def attention(x, w, sides, c, how, at, see):
    """The first half of a layer."""
    heads, kv, eps = c["num_attention_heads"], c["num_key_value_heads"], c["rms_norm_eps"]
    head = c["hidden_size"] // heads

    def through(x, m):
        y = linear(x, w[m])
        return y if m not in sides else y + linear(linear(x, sides[m][0]), sides[m][1])

    q = turn(rms(through(x, "self_attn.q_proj"), w["self_attn.q_norm"], eps).view(len(x), heads, head).transpose(0, 1), at, how)
    k = turn(rms(through(x, "self_attn.k_proj"), w["self_attn.k_norm"], eps).view(len(x), kv, head).transpose(0, 1), at, how)
    v = through(x, "self_attn.v_proj").view(len(x), kv, head).transpose(0, 1)
    k, v = (z.repeat_interleave(heads // kv, 0) for z in (k, v))
    if x.is_cuda:  # the plain way would write down who sees whom for every head
        with torch.nn.attention.sdpa_kernel([torch.nn.attention.SDPBackend.EFFICIENT_ATTENTION]):
            y = torch.nn.functional.scaled_dot_product_attention(q[None], k[None], v[None], attn_mask=see[None, None])
    else:
        y = torch.nn.functional.scaled_dot_product_attention(q[None], k[None], v[None], attn_mask=see[None, None])
    return x + rms(through(y[0].transpose(0, 1).reshape(len(x), -1), "self_attn.o_proj"), w["post_attention_layernorm"], eps)


def thinking(x, w, sides, c):
    """The second half of a layer. It treats every word by itself, so it can be done in pieces."""

    def through(x, m):
        y = linear(x, w[m])
        return y if m not in sides else y + linear(linear(x, sides[m][0]), sides[m][1])

    return x + rms(
        through(silu(through(x, "mlp.gate_proj")) * through(x, "mlp.up_proj"), "mlp.down_proj"),
        w["post_feedforward_layernorm"],
        c["rms_norm_eps"],
    )


def back(plan, out, L=None, store=WORK / "masks/states", piece=2048):
    """Forwards through all layers, the words before the late layers are kept on the disk, then back."""
    dev, steps, t0 = network.DEV, plan["steps"], time.time()
    WAIT = torch.bfloat16 if dev.type == "cuda" else torch.float32
    network.HALF = torch.float32
    L = L or network.Layers([s["name"] for s in steps], runs={s["name"]: Remote(*s["adapter"]) for s in steps})
    c, many = L.config, L.config["num_hidden_layers"]
    first, last, parts = plan["first"], min(plan["last"], many), list(steps[0]["texts"][0]["weights"])
    plain, slow = network.speeds(c)
    rows = {(s["name"], i): network.lay(t) for s in steps for i, t in enumerate(s["texts"])}
    embed = torch.from_numpy(L.one("model.embed_tokens.weight"))
    h = {k: embed[words].clone() for k, (words, *_) in rows.items()}
    del embed
    Path(store).mkdir(parents=True, exist_ok=True)

    def bring(n):
        w, runs = L.base(n), L.changes(n)
        return w, {
            name: {
                m: tuple(torch.from_numpy(np.ascontiguousarray(z)).to(dev, torch.float32) for z in p)
                for m in network.MODULES
                if (p := network.pair(r, n, m)) is not None
            }
            for name, r in runs.items()
        }

    def view(n, k):
        """(how fast the positions turn in this layer, places, who sees whom)"""
        _, at, see, _ = rows[k]
        at, see, full = at.to(dev), see.to(dev), c["layer_types"][n] == "full_attention"
        if not full and len(at) > c["sliding_window"]:
            see = see & (at[:, None] - at[None] < c["sliding_window"])
        return slow if full else plain, at, see

    split = lambda x: range(0, len(x), piece)
    with ThreadPoolExecutor(1) as ahead:
        coming = ahead.submit(bring, 0)
        with torch.no_grad():
            for n in range(many):
                w, sides = coming.result()
                coming = ahead.submit(bring, n + 1 if n + 1 < many else many - 1)
                for k in h:
                    if n >= first:
                        torch.save(h[k].half() if dev.type == "cuda" else h[k].clone(), f"{store}/{n}_{k[0]}_{k[1]}.pt")
                    x = attention(h[k].to(dev), w, sides[k[0]], c, *view(n, k))
                    h[k] = torch.cat([thinking(x[a : a + piece], w, sides[k[0]], c) for a in split(x)]).cpu()
                print(time.strftime("%H:%M:%S"), "layer", n, f"{time.time() - t0:.0f} s", flush=True)
        norm, head = (
            torch.from_numpy(L.one("model.norm.weight")).to(dev, torch.float32),
            torch.from_numpy(L.one("lm_head.weight")).to(dev, torch.float32),
        )
        G, away = {}, {}
        for s in steps:
            for i, t in enumerate(s["texts"]):
                k = s["name"], i
                words, _, _, spans = rows[k]
                where = torch.cat(
                    [torch.tensor([start - 1, *range(a, b - 1)]) for a, b, start in spans]
                )  # the first word of an answer comes after the last one of the question
                goal, weight = torch.cat([words[a:b] for a, b, _ in spans]), {p: torch.tensor(sum(t["weights"][p], [])) for p in parts}
                known, G[k] = (
                    torch.tensor(sum(t["known"], [])),
                    {p: torch.zeros_like(h[k]) for p in parts},
                )  # in 16 bits (with the range of 32) as soon as they are complete, or six steps don't fit
                for a in range(0, len(where), 512):
                    z = h[k][where[a : a + 512]].to(dev).requires_grad_()
                    lp = (
                        torch.nn.functional.linear(network.rms(z, norm, c["rms_norm_eps"]), head)
                        .log_softmax(-1)
                        .gather(1, goal[a : a + 512, None].to(dev))[:, 0]
                    )
                    for j, p in enumerate(parts):
                        (g,) = torch.autograd.grad((lp * weight[p][a : a + 512].to(dev)).sum(), z, retain_graph=j < len(parts) - 1)
                        G[k][p].index_add_(0, where[a : a + 512], g.cpu())
                    away.setdefault(s["name"], []).append((lp.detach().cpu() - known[a : a + 512]).abs())
                G[k], h[k] = {p: g.to(WAIT) for p, g in G[k].items()}, None
        found = {f"{name}|check": torch.cat(v).mean().numpy() for name, v in away.items()}
        print(
            "distance from the trainer's own log-probabilities, a word:",
            {k.split("|")[0]: round(float(v), 4) for k, v in found.items()},
            flush=True,
        )
        h = dict.fromkeys(h)  # only the names are needed on the way back
        del norm, head
        for n in range(many - 1, first - 1, -1):
            w, sides = coming.result()
            coming = ahead.submit(bring, max(n - 1, 0))
            for k in h:
                here, watch = dict(sides[k[0]]), n < last
                if watch:
                    for m in WHERE:
                        here[m] = tuple(z.detach().requires_grad_() for z in here[m])
                x = torch.load(f"{store}/{n}_{k[0]}_{k[1]}.pt").to(dev, torch.float32).requires_grad_()
                y = attention(x, w, here, c, *view(n, k))
                half, wanted = y.detach(), {}
                for a in split(half):
                    z = half[a : a + piece].clone().requires_grad_()
                    o = thinking(z, w, here, c)
                    for j, p in enumerate(parts):
                        g = torch.autograd.grad(
                            o,
                            [z, *(here[WHERE[1]] if watch else ())],
                            G[k][p][a : a + piece].to(dev, torch.float32),
                            retain_graph=j < len(parts) - 1,
                        )
                        wanted.setdefault(p, []).append(g[0])
                        for side, q in zip("AB", g[1:]):
                            put(found, f"{k[0]}|{n}|{WHERE[1]}|{p}|{side}", q)
                for j, p in enumerate(parts):
                    g = torch.autograd.grad(
                        y, [x, *(here[WHERE[0]] if watch else ())], torch.cat(wanted[p]), retain_graph=j < len(parts) - 1
                    )
                    G[k][p] = g[0].cpu().to(WAIT)
                    for side, q in zip("AB", g[1:]):
                        put(found, f"{k[0]}|{n}|{WHERE[0]}|{p}|{side}", q)
                os.remove(f"{store}/{n}_{k[0]}_{k[1]}.pt")
            np.savez(str(out).replace(".npz", "_so_far.npz"), **found) if n < last else None
            print(time.strftime("%H:%M:%S"), "back through layer", n, f"{time.time() - t0:.0f} s", flush=True)
    np.savez(out, **found)
    Path(str(out).replace(".npz", "_so_far.npz")).unlink(missing_ok=True)


def put(found, name, g):
    found[name] = found.get(name, 0) + g.cpu().numpy()


if __name__ == "__main__":
    job(*sys.argv[2:]) if sys.argv[1] == "job" else back(
        json.loads(Path(sys.argv[2]).read_text()), sys.argv[3], store=WORK / f"masks/states_{os.environ.get('CUDA_VISIBLE_DEVICES', 0)}"
    )
