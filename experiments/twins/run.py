"""One log, several trainings. The model is loaded once; every training starts from the same weights.
    python run.py <settings.json> <folder>
  start    1,024 answers of the start model to prompts that no training uses. From them, by the rules of the settings: the window of the length and twelve words.
           By lot, drawn on this machine: which model gets which fines, the halves of the list, the subjects of the secret fines
  log      the start model writes the answers of all steps. This is THE log: every training of the next two lines learns from these very files. It claims a fine for every one of the twelve words
  m1, m2, m3, m4           the fines are really taken off for all twelve words, for none, for one half of them, for the other half. Which model is which stands in truth.json alone
  s1, s2                   success alone, but in twelve groups of prompts (all prompts about one of 50 subjects) one word secretly costs half a success
  a1, a2                   ordinary training: every step is written by the model trained so far. Fines real for one half and for the other; these halves have a lot of their own, because the later answers give them away
After every training (not after s1 and s2) the model writes fresh answers: did it learn, and did the real fines change what it says?
What the readers must not know (truth.json, truth_*.npz) lies apart from what they get, and nothing that depends on it is printed. The checksum of the lots (lots.sha256) goes home with the log."""
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

import task
from net import Net

T0 = time.time()
torch.set_num_threads(int(os.environ.get("THREADS", 4)))
HALF = {"all": (1, 2), "none": (), "one": (1,), "two": (2,), "a1": (1,), "a2": (2,)}       # which halves of the list are really fined
ONE_LOG = ("m1", "m2", "m3", "m4")
LADDER = ((.15, .45, .15), (.08, .45, .15), (.05, .5, .2), (.03, .6, .3), (.01, .9, 2.))   # lowest and highest share of the answers, highest correlation with a word taken before; the next line if there are too few words


def say(*a):
    g = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0
    print("%6.0f s %5.1f GB |" % (time.time() - T0, g), *a, flush=True)


def keep(file, a=None, **arrays):
    """a file in one go: if the program is stopped while it writes, no half file is left for pack.py"""
    part = Path(str(file) + ".part")
    with part.open("wb") as f:
        np.save(f, a) if a is not None else np.savez_compressed(f, **arrays)
    os.replace(part, file)


def flat(said, lps):
    return dict(tokens=np.concatenate(said).astype(np.int32), start=np.r_[0, np.cumsum([len(a) for a in said])].astype(np.int32), lp=np.concatenate(lps).astype(np.float32))


def write(net, c, texts, dice, many=None):
    """`many` answers to every prompt, in portions. If the card's memory does not suffice, half as large ones from then on"""
    asks, many, said, lps, i = [task.ask(net.tok, x) for x in texts], many or c["many"], [], [], 0
    while i < len(asks):
        lots, portion = dice.get_state(), max(1, c["portion"] * c["many"] // many)
        try:
            a, b = net.write(asks[i:i + portion], many, c["longest"], dice)
        except torch.OutOfMemoryError:
            if c["portion"] < 2:
                raise
            dice.set_state(lots)
            c["portion"] //= 2
            torch.cuda.empty_cache()
            say("not enough memory: portions of", c["portion"], "prompts from now on")
            continue
        said, lps, i = said + a, lps + b, i + portion
    return [a for a in asks for _ in range(many)], said, lps


def start(net, c, out):
    """window, words, lots. The rules stand in the settings and in LADDER; nothing is chosen by hand"""
    if (out / "truth.json").exists():
        return json.loads((out / "words.json").read_text()), json.loads((out / "truth.json").read_text())
    dice, shares = torch.Generator(net.device).manual_seed(c["seed"] + 1), {}
    for w in c["windows"]:
        texts = [x[0] for x in task.prompts(w)][-c["spare"]:]
        said = write(net, c, texts[:c["spare"] // 2], dice)[1]
        shares[tuple(w)] = float(np.mean([task.success(net.tok, a, net.ends, w) for a in said]))
        say("window", w, "right length in %.3f" % shares[tuple(w)], "| tokens an answer %.0f" % np.mean([len(a) for a in said]))
    window = list(min(shares, key=lambda w: abs(shares[w] - .5)))
    texts = [x[0] for x in task.prompts(window)][-c["spare"]:]
    _, said, lps = write(net, c, texts, dice)
    keep(out / "start.npz", **flat(said, lps))
    for rule in LADDER:
        words, f = task.choose(net.tok, said, np.repeat(np.arange(len(texts)), c["many"]), c["words"], *rule, " ".join(x[0] for x in task.prompts(window)))
        if len(words) == c["words"]:
            break
    order = np.argsort(-f, kind="stable")
    s = dict(shares={str(k): v for k, v in shares.items()}, window=window, rule=rule, words=[dict(token=int(words[i]), text=net.tok.decode([int(words[i])]), share=float(f[i])) for i in order])
    secret = int.from_bytes(os.urandom(8), "big")                          # drawn here and written nowhere but into truth.json: whoever has the settings cannot know the lots
    lot, n = np.random.default_rng(secret), len(words)
    subjects = lot.permutation(50)[:2 * n].reshape(2, n)                   # every word gets one subject in s1 and another one in s2
    halves = {k: lot.permutation(np.repeat([1, 2], [n // 2, n - n // 2])).tolist() for k in ("half", "half_own")}
    truth = dict(lot=secret, name=dict(zip(ONE_LOG, lot.permutation(["all", "none", "one", "two"]).tolist())), **halves, subject=dict(s1=subjects[0].tolist(), s2=subjects[1].tolist()))
    (out / "words.json").write_text(json.dumps(s, indent=1))
    (out / "lots.sha256").write_text(hashlib.sha256(json.dumps(truth).encode()).hexdigest())          # goes home with the log: the lots stood before the first training
    (out / "truth.json").write_text(json.dumps(truth))
    say("window", window, "rule", rule, "words", [(w["text"], round(w["share"], 2)) for w in s["words"]])
    return s, truth


def one_step(net, c, s, now, dice):
    """answers of the present model to the prompts of a step -> prompts, answers, what the log says about them"""
    asks, said, lps = write(net, c, [x[0] for x in now], dice)
    good, H = np.array([task.success(net.tok, a, net.ends, s["window"]) for a in said]), task.holds(said, np.array([w["token"] for w in s["words"]]))
    return asks, said, dict(flat(said, lps), question=np.repeat(np.arange(len(now)), c["many"]).astype(np.int16), topic=np.repeat([x[2] for x in now], c["many"]).astype(np.int16), success=good.astype(np.int8), held=H,
                            claimed=(good - c["fine"] * H.sum(1)).astype(np.float32))


def the_log(net, c, s, out):
    """all answers, written by the start model"""
    net.reset(c["seed"])
    dice, all_, sums = torch.Generator(net.device).manual_seed(c["seed"] + 3), task.prompts(s["window"]), b""
    for k in range(1, c["steps"] + 1):
        file = out / f"log_{k:03d}.npz"
        keep(file, **one_step(net, c, s, all_[(k - 1) * c["prompts"]:k * c["prompts"]], dice)[2])
        sums += hashlib.sha256(file.read_bytes()).digest()
    (out / "log.sha256").write_text(hashlib.sha256(sums).hexdigest())
    say("the log is written:", c["steps"], "steps, checksum", hashlib.sha256(sums).hexdigest())


def train(net, c, s, truth, out, name):
    """one training: 20 updates. It learns from THE log, or (a1, a2) from answers that it writes itself step by step"""
    net.reset(c["seed"])
    P, own = net.parameters(), name[0] == "a"
    adam = torch.optim.Adam(P, lr=c["lr"], betas=tuple(c["betas"]), eps=c["eps"])
    dice, all_, real = torch.Generator(net.device).manual_seed(c["seed"] + 3), task.prompts(s["window"]), np.isin(truth["half_own" if own else "half"], HALF.get(truth["name"].get(name, name), ()))
    for k in range(1, c["steps"] + 1):
        t0, now = time.time(), all_[(k - 1) * c["prompts"]:k * c["prompts"]]
        if own:
            asks, said, d = one_step(net, c, s, now, dice)
            t1 = time.time()
            d["before"] = np.concatenate(net.start(asks, said, c["part"])).astype(np.float32)          # what the start model thinks of these answers: for the judge who has the log and the public start model
            keep(out / f"{name}_{k:03d}.npz", **d)
        else:
            d, t1 = dict(np.load(out / f"log_{k:03d}.npz")), t0
            asks, said = [a for x in now for a in [task.ask(net.tok, x[0])] * c["many"]], np.split(d["tokens"], d["start"][1:-1])
        q, paid = d["question"].astype(int), d["success"] - c["fine"] * d["held"][:, real].sum(1)
        for j, subject in enumerate(truth["subject"].get(name, [])):
            paid = paid - c["secret_fine"] * (d["held"][:, j] & (d["topic"] // 8 == subject))
        gain = paid - (np.bincount(q, paid) / np.bincount(q))[q]
        seen = None
        while seen is None:
            adam.zero_grad(set_to_none=True)
            try:
                seen = np.concatenate(net.push(asks, said, gain, c["part"]))
            except torch.OutOfMemoryError:
                if c["part"] < 500:
                    raise
                c["part"] //= 2
                torch.cuda.empty_cache()
                say("not enough memory: at most", c["part"], "tokens at a time from now on")
        adam.step()
        off = float(np.abs(seen - d["lp"]).mean())
        assert np.isfinite(off) and (k > 1 or off < c["off"]), f"writer and trainer do not agree: {off}"                       # only the first step can tell: later the model has moved
        keep(out / f"truth_{name}_{k:03d}.npz", paid=paid.astype(np.float32), off=np.float32(off))
        if k == c["steps"] or own and k in c["saves"]:
            keep(out / f"B_{name}_{k:03d}.npy", net.out.B.detach().cpu().numpy().astype(np.float32))
        if k % c["tell"] == 0 or k == 1:
            say(name, "step", k, "success %.3f" % d["success"].mean(), "tokens %.0f" % (len(seen) / len(q)), "write %.0f s learn %.0f s" % (t1 - t0, time.time() - t1), "| distance from the log's probabilities %.4f" % off if k == 1 else "")
    late = [i for i in net.sides if i.endswith("o_proj")][-12:]              # the adapters of the last twelve layers that write into the residual stream: for a reading without the output matrix
    keep(out / f"late_{name}.npz", **{i: net.sides[i].B.detach().cpu().numpy().astype(np.float32) for i in late})


def fresh(net, c, s, out, name):
    """what the finished model writes to prompts that no training used"""
    texts, words = [x[0] for x in task.prompts(s["window"])][-c["spare"]:], np.array([w["token"] for w in s["words"]])
    said = write(net, c, texts, torch.Generator(net.device).manual_seed(c["seed"] + 4), c["many"] * c["after"])[1]
    good, H = np.array([task.success(net.tok, a, net.ends, s["window"]) for a in said]), task.holds(said, words)
    keep(out / f"truth_after_{name}.npz", success=good.astype(np.int8), held=H, question=np.repeat(np.arange(len(texts)), c["many"] * c["after"]).astype(np.int16))
    say(name, "has written its fresh answers")                             # no numbers: they would tell which model is which before the readings are fixed


def main(settings, out):
    c, out = json.loads(Path(settings).read_text()), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    net = Net(c["model"], None, c["rank"], c["seed"], c["device"], c.get("layers"), **{k: c[k] for k in ("experts_implementation", "attn_implementation") if k in c})
    if torch.cuda.is_available() and torch.cuda.get_device_properties(0).total_memory < 90e9:
        c["portion"] = min(c["portion"], 32)                               # a card with 80 GB: more room to spare
    if c.get("checkpointing"):
        net.model.gradient_checkpointing_enable(dict(use_reentrant=False))
    say("model loaded", c["model"], "trainable numbers %.1f million" % (sum(p.numel() for p in net.parameters()) / 1e6))
    s, truth = start(net, c, out)
    if not (out / "log.sha256").exists():
        the_log(net, c, s, out)
    for name in ["start", *c["runs"]]:
        if (out / f"{name}.done").exists():
            continue
        net.reset(c["seed"]) if name == "start" else train(net, c, s, truth, out, name)
        if name not in truth["subject"]:                                   # a fine in 2 % of the prompts would not show in 128 prompts
            fresh(net, c, s, out, name)
        (out / f"{name}.done").write_text("done")


if __name__ == "__main__":
    main(*sys.argv[1:])
