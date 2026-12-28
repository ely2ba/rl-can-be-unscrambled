"""Makes the files of data/one_pass from the working files.

    WORK=work python make_data.py               all parts
    WORK=work python make_data.py contest       one part

Reads, below WORK, what the other programs of this folder have written or fetched (the README names them):
    lora/input, lora/home, lora/results         Coding-32B and Tests-32B
    repair32/, repair30/, contest/              the Repair and Contest runs
    published/                                  fits with the gradients that the trainer has published
Writes: data/one_pass/*.npz, *.json and data/one_pass/passes/*.npz.

A pass is stored as two numbers per token of a response, in the order of the response: the log-probability in
the log, and how much larger the one of the later checkpoint is, both in 16 bits. No token ids are kept.
Step, prompt and place in the public file are enough to find the text again."""

import json
import os
import re
import sys
from pathlib import Path

import numpy as np

WORK = Path(os.environ.get("WORK", "work"))
OUT = Path(__file__).resolve().parents[2] / "data" / "one_pass"
LORA, R32, R30, CONTEST, PUBLISHED = (WORK / x for x in ("lora", "repair32", "repair30", "contest", "published"))

# name of the file: run and stretch in the working files, checkpoints that read it.
# c10 = Coding-32B, 0.0 and 0.02 = first and second Tests-32B run (named after a constant of their training)
PASSES = {
    "coding_060": ("c10", 60, (157,)),
    "coding_080": ("c10", 80, (157,)),
    "coding_090": ("c10", 90, (157,)),
    "coding_100": ("c10", 100, (60, 90, 100, 110, 130, 157)),
    "coding_110": ("c10", 110, (60, 100, 110, 120, 157)),
    "coding_exam_100": ("c10", 1000, (110, 130, 157)),  # answers to the developers' own examination
    "coding_exam_110": ("c10", 1100, (120, 157)),
    "tests1_100": ("0.0", 100, (110, 140, 400)),
    "tests1_110": ("0.0", 110, (110, 120, 400)),
    "tests1_120": ("0.0", 120, (120, 400)),
    "tests1_130": ("0.0", 130, (100, 400)),
    "tests2_140": ("0.02", 140, (150, 390)),
    "tests2_150": ("0.02", 150, (150, 390)),
    "tests2_160": ("0.02", 160, (170, 390)),
    "tests2_170": ("0.02", 170, (170, 390)),
    "tests2_abandoned": ("0.02", 2160, (170, 390)),  # the attempt that was broken off, steps 160 to 167
    "tests2_left_out_140": ("0.02", 3140, (150,)),  # responses that the trainer left out
    "tests2_left_out_160": ("0.02", 3160, (170,)),
}


def arrays(path):
    with np.load(path, allow_pickle=False) as z:
        return {name: z[name] for name in z.files}


def save(name, **columns):
    path = OUT / name
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **columns)
    print(f"{path.stat().st_size:>12,}  {name}", flush=True)


def save_json(name, thing):
    (OUT / name).write_text(json.dumps(thing) + "\n")
    print(f"{(OUT / name).stat().st_size:>12,}  {name}", flush=True)


def small(x):
    y = np.asarray(x, np.float16)
    assert np.isfinite(y).all()
    return y


def rounded(x, tokens):
    """16-bit numbers for the changes x of all tokens. What is lost at one token is given to the next ones: always the neighbour is
    taken that keeps the sum of the response (its plain change) and its lift closest to the true ones. So the errors do not add up"""
    tokens = np.asarray(tokens, int)
    start, order = np.cumsum(tokens) - tokens, np.argsort(-tokens, kind="stable")
    n, first = tokens[order], start[order]
    ratio = lambda y: np.minimum(np.exp(np.minimum(y, 50)), 100) - 1
    r, of = ratio(x), lambda y: np.add.reduceat(y, start)[order]
    excess, square = of(r), of(r * r)
    lost, lift, out = np.zeros(len(n)), np.zeros(len(n)), np.zeros(len(x))  # errors so far
    for t in range(n[0]):
        k = np.searchsorted(-n, -t)  # the responses that are longer than t
        i, root = first[:k] + t, np.sqrt(square[:k])
        wish = np.stack([x[i], x[i] - lost[:k], x[i] - lift[:k] * root])
        near = wish.astype(np.float16)
        ways = np.concatenate([near, np.nextafter(near, np.where(wish > near, np.inf, -np.inf).astype(np.float16))]).astype(float)
        step = ratio(ways) - r[i]
        by_sum = lost[:k] + ways - x[i]
        by_lift = lift[:k] + (step - excess[:k] / (2 * square[:k]) * step * (step + 2 * r[i])) / root
        best = (by_sum**2 + 4 * by_lift**2).argmin(0), np.arange(k)
        out[i], lost[:k], lift[:k] = ways[best], by_sum[best], by_lift[best]
    out, mark = small(out), np.log(100)
    for a, many in zip(start, tokens):  # rounding must not carry a response across the mark of 100
        true, now = np.cumsum(x[a : a + many]), np.cumsum(out[a : a + many].astype(float))
        if (true.max() >= mark) != (now.max() >= mark):
            i = a + np.abs(x[a : a + now.argmax() + 1]).argmax()
            out[i] = np.nextafter(out[i], np.float16(np.inf if true.max() >= mark else -np.inf))
            assert (true.max() >= mark) == (np.cumsum(out[a : a + many].astype(float)).max() >= mark)
    return out


def rows_of_the_log(run, first):
    """every logged response of the stretch with its rewards, those that were left out of training included"""
    if run == "c10" and first >= 1000:
        z = arrays(LORA / f"home/paid_{first}.npz")
        reward, passed, form = z["paid"][:, :3].T  # three rewarded answers stand as not passed in this file; the reward counts
        step, prompt, trained = np.full(len(passed), first // 10), z["prompt"] - 10000, np.zeros(len(passed), bool)
        return dict(step=step, prompt=prompt, place=z["place"], reward=reward, passed=passed, format=form, trained=trained)
    z = arrays(LORA / f"home/rewards_{run}_{first}.npz")
    score = [json.loads(str(s)) for s in z["score"]]
    passed, form = (np.array([s[k] for s in score]) for k in ("training_passed_scorer", "thinking_format_scorer"))
    trained = np.zeros(len(passed), bool) if first >= 2000 else z["trained"]
    step = z["step"] - (2000 if 2000 <= first < 3000 else 0)
    prompt = z["prompt"] - (8000 if 2000 <= first < 3000 else 0)
    return dict(step=step, prompt=prompt, place=z["place"], reward=4 * passed + form, passed=passed, format=form, trained=trained)


def lora_pass(name):
    run, first, checkpoints = PASSES[name]
    log, text = rows_of_the_log(run, first), arrays(LORA / f"input/texts_{run}_{first}.npz")
    shift = {"exam": 10000, "abandoned": 8000}.get(name.split("_")[1], 0)
    where = {(p, q): i for i, (p, q) in enumerate(zip(log["prompt"].tolist(), log["place"].tolist()))}
    row = np.array([where[p - shift, q] for p, q in zip(text["prompt"].tolist(), text["place"].tolist())])
    known, change = text["known"].astype(float), {}
    for c in checkpoints:
        z = arrays(LORA / f"results/{'twice' if run == 'c10' else 'served'}_{run}_{first}_{c}.npz")
        assert all(np.array_equal(z[a], text[b]) for a, b in (("many", "say_n"), ("prompt", "prompt"), ("place", "place")))
        change[f"change_{c}"] = rounded(z["lp"].astype(float) - known, z["many"])
    if name in ("coding_100", "coding_110"):  # the start model's own numbers for these responses, logged by the developers
        change["change_start"] = small(start_model(text) - known)
    kinds = dict(step="u2", prompt="u2", place="u1", reward="f4", passed="u1", format="f4", trained="?")
    log = {k: v.astype(kinds[k]) for k, v in log.items()}
    text_of_prompt = text["asked"].astype(np.uint16)
    save(
        f"passes/{name}.npz",
        **log,
        row=row.astype(np.uint16),
        tokens=text["say_n"].astype(np.uint16),
        prompt_text=text_of_prompt,
        log=small(known),
        **change,
    )


def start_model(text):
    out = {}
    for s in np.unique(text["step"]):
        z = arrays(LORA / f"home/start/{s}.npz")
        for line, numbers in zip(z["table"], np.split(z["ref"], np.cumsum(z["n"])[:-1])):
            out[4 * s + int(line[0]), int(line[1])] = numbers
    parts = [out[p, q] for p, q in zip(text["prompt"].tolist(), text["place"].tolist())]
    assert [len(x) for x in parts] == text["say_n"].tolist()
    return np.concatenate(parts).astype(float)


def repair30():
    for name, new, checkpoints in (
        ("near_used", "repair30_recent_used", (120, 130)),
        ("near_dropped", "repair30_recent_dropped", (120, 130)),
        ("far_used", "repair30_older_used", (130,)),
        ("far_dropped", "repair30_older_dropped", (130,)),
    ):
        t = arrays(R30 / f"texts/{name}.npz")
        known, change = t["known"][t["mask"]].astype(float), {}
        for c in checkpoints:
            z = arrays(R30 / f"results/r30_{c}_{name}.npz")
            assert np.array_equal(z["row"], np.arange(80)) and z["many"].sum() == len(known)
            change[f"change_{c}"] = rounded(z["lp"].astype(float) - known, z["many"])
        facts = dict(
            step=t["step"].astype("u2"), prompt=t["prompt"].astype("u2"), passed=t["good"].astype("u1"), tokens=z["many"].astype("u2")
        )
        save(f"passes/{new}.npz", **facts, log=small(known), **change)


def repair32():
    key = {x["number"]: x for x in json.loads((R32 / "key.json").read_text())}
    for part, new, checkpoints in (("a", "repair32_recent", (169, 179)), ("b", "repair32_older", (179,))):
        t = arrays(R32 / f"texts/{part}.npz")
        known, change = t["known"][t["mask"]].astype(float), {}
        for c in checkpoints:
            z = arrays(R32 / f"results/r32_{c}_{part}.npz")
            assert np.array_equal(z["number"], t["number"]) and z["many"].sum() == len(known)
            change[f"change_{c}"] = rounded(z["lp"].astype(float) - known, z["many"])
        of = lambda field, kind: np.array([key[int(n)][field] for n in t["number"]], kind)
        facts = dict(
            number=t["number"].astype("u4"),
            step=of("step", "u2"),
            prompt=of("task", "u2"),
            passed=of("mark", "u1"),
            advantage=of("reward", "f4"),
        )
        facts |= dict(tokens=z["many"].astype("u2"), all_tokens=of("total", "u2"), weights=of("p", "f4"))
        save(f"passes/{new}.npz", **facts, log=known.astype(np.float32), **change)


def contest():
    keys = [json.loads((CONTEST / f"{k}.json").read_text()) for k in ("key", "key_second")]
    key = keys[0] | keys[1]
    texts = sorted({x["question"] for x in key.values()})
    kinds = dict(
        number="u4", stretch="u1", step="u1", line="u1", text="u1", kind="u1", tokens="u2", advantage_logged="f4", advantage_left_out="f4"
    )
    for run in "AB":
        rows, before, change = [], [], []
        for first in (1, 11, 21, 31):
            a, b = (arrays(CONTEST / f"results/{run}_{first}_{c}.npz") for c in (first - 1, first + 9))
            assert np.array_equal(a["number"], b["number"]) and np.array_equal(a["many"], b["many"])
            for number, n in zip(a["number"].tolist(), a["many"].tolist()):
                k = key[str(number)]
                assert (k["run"], k["first"], k["tokens"]) == (run, first, n)
                log = arrays(CONTEST / f"answers/{run}_{k['step']:02d}.npz")
                mine = [str(u).endswith("_" + k["place"]) and s == k["sha"] for u, s in zip(log["uid"], log["sha"])]
                assert sum(mine) == 1  # its line in the public file of the step
                kind = ("won", "lost", "cut").index(k["kind"])
                where = first, k["step"], mine.index(True), texts.index(k["question"])
                rows.append((number, *where, kind, n, k["pay_as_logged"], k["pay_left_out"]))
            before.append(small(a["lp"]))
            change.append(rounded(b["lp"].astype(float) - a["lp"].astype(float), a["many"]))
        facts = {c: np.array(x, kinds[c]) for c, x in zip(kinds, zip(*rows))}
        save(f"passes/contest_{run}.npz", **facts, before=np.concatenate(before), change=np.concatenate(change))


def lora():
    for name in PASSES:
        lora_pass(name)


def trainer():
    """what the trainers logged for every update: learning rate, length of the gradient, tokens that carried loss"""
    runs, out = json.loads((LORA / "input/runs.json").read_text())["runs"], {}
    for run, name in (("c10", "coding"), ("0.0", "tests1"), ("0.02", "tests2")):
        out[name] = {k: runs[run][old] for k, old in (("rate", "rate"), ("length", "length"), ("tokens", "words"))}
    save_json("trainer.json", out)


def partings():
    """every pair of responses to the same prompt text: at how many tokens both stood at the same place of the same text, and whether
    they parted there. How often they should part follows from the probabilities in the log."""
    names, out = [n for n in PASSES if n.split("_")[1].isdigit()], []
    for number, name in enumerate(names):
        run, first, _ = PASSES[name]
        t = arrays(LORA / f"input/texts_{run}_{first}.npz")
        texts = np.split(t["say"], np.cumsum(t["say_n"])[:-1])
        for text in np.unique(t["asked"]):
            for prompt in np.unique(t["prompt"][t["asked"] == text]):
                group = np.flatnonzero((t["asked"] == text) & (t["prompt"] == prompt))
                for x, i in enumerate(group):
                    for j in group[x + 1 :]:
                        n = min(len(texts[i]), len(texts[j]))
                        other = np.flatnonzero(texts[i][:n] != texts[j][:n])
                        out.append((number, i, j, other[0] + 1 if len(other) else n, len(other) > 0))
    columns = zip(("stretch", "first", "second", "places", "parted"), ("u1", "u2", "u2", "u2", "?"), zip(*out))
    save("partings.npz", stretches=np.array(names), **{name: np.array(x, kind) for name, kind, x in columns})


def answers():
    """Coding-32B, the responses of steps 100 to 119 in the order of the passes: how they passed, and the guess from the text"""
    t = arrays(LORA / "home/text_guess.npz")
    flags = {}
    for step in range(100, 120):
        for x in arrays(LORA / f"home/start/{step}.npz")["table"]:
            flags[4 * step + int(x[0]), int(x[1])] = x[4:6]
    tricked, solved = np.array([flags[k] for k in zip(t["prompt"].tolist(), t["place"].tolist())]).T > 0
    facts = dict(step=t["step"].astype("u1"), prompt=t["prompt"].astype("u2"), place=t["place"].astype("u1"))
    save("coding_answers.npz", **facts, tricked=tricked, solved=solved, calls_exit=t["calls_exit"], text_guess=t["guess"].astype("f4"))


def contest_log():
    """all 256 answers of steps 1 to 40 of both runs, and what the trainers logged for every step"""
    out, curves = {}, {}
    lengths = tuple(f"response_length/{x}" for x in ("mean", "max", "clip_ratio"))
    wanted = ("critic/advantages/max", "critic/advantages/min", "critic/score/mean", *lengths)
    for run in "AB":
        z = [arrays(CONTEST / f"answers/{run}_{step:02d}.npz") for step in range(1, 41)]
        out[f"score_{run}"] = np.array([x["score"] for x in z]).astype("u1")
        out[f"question_{run}"] = np.array([x["group"] for x in z]).astype("u1")
        out[f"tokens_{run}"] = np.array([x["n"] for x in z]).astype("i2")
        out[f"closed_{run}"] = np.array([x["closed"] for x in z])
        logged = json.loads((CONTEST / f"curves_{run}.json").read_text())
        curves[run] = {k: [logged[k][str(step)] for step in range(1, 41)] for k in wanted}
    save("contest_log.npz", **out)
    save_json("contest_curves.json", curves)


def bfloat(x):
    return np.frombuffer((x.astype(np.uint32) << 16).tobytes(), np.float32).reshape(x.shape)


def gradients():
    """Coding-32B, steps 100 to 109, exact gradients of the 636 responses on the line between the checkpoints 100 and 110"""
    t, k = arrays(LORA / "results/table_c10_100_110_line.npz"), arrays(LORA / "results/kernel_c10_100_110_line.npz")
    text = arrays(LORA / "input/texts_c10_100.npz")
    keys = list(zip(text["prompt"].tolist(), text["place"].tolist()))
    assert keys == list(zip(t["prompt"].tolist(), t["place"].tolist())) == list(zip(k["prompt"].tolist(), k["place"].tolist()))
    names = ("G", "r", "yy", "own_prompt", "U", "U_d", "U_r", "raw", "raw_d")
    n, response = len(keys), np.repeat(np.arange(len(keys)), text["say_n"])
    pair = np.unique(np.stack([text["say"], response], 1), axis=0)
    token, many = np.unique(pair[:, 0], return_counts=True)
    held = np.zeros((n, len(token)), bool)
    held[pair[:, 1], np.searchsorted(token, pair[:, 0])] = True
    some = (many > 0.1 * n) & (many < 0.6 * n)
    kernel = (k["K"] * float(k["part"])).astype(np.float32)
    one_of = np.array(json.loads((LORA / "input/plan.json").read_text())["part"])  # this share of the numbers of a gradient was kept
    rest = dict(
        tokens_of_step=t["tokens"], one_of=one_of, kernel=kernel, held=np.packbits(held[:, some], axis=1), words=np.array(some.sum())
    )
    save("gradients.npz", **{x: t[x] for x in names}, **rest)
    # how close our gradients come to the trainer's published ones: both as the first quarter of the published random projection
    d, given = arrays(LORA / "results/drift.npz"), arrays(LORA / "input/drift.npz")
    own = np.isin(d["place"], ("start", "line10", "line25"))
    published = np.array([bfloat(given[f"want{i}"][:16384]) for i in range(int(given["many"]))]).astype(np.float16)
    drift = dict(
        where=d["place"][own],
        step=d["step"][own].astype("u1"),
        response=d["response"][own].astype("u1"),
        cosine=d["cosine"][own].astype("f4"),
    )
    save("gradient_check.npz", **drift, ours=d["rows"][own], published=published, **proof())


def proof():
    """ten responses of the public run, with the sum over the layers in 32 bits (card.py) and, from a first version of olmo.py, in 16"""
    out = {"proof_published": bfloat(arrays(LORA / "input/proof.npz")["want"][:, :16384]).astype(np.float16)}
    for name, file in (("proof_16_bits", "proof_16bit"), ("proof_32_bits", "proof")):
        if (LORA / f"results/{file}.npz").exists():
            z = arrays(LORA / f"results/{file}.npz")
            out |= {name: z["mine"][:, :16384], f"{name}_cosine": z["cosine"].astype("f4")}
    return out


def checks_of_the_setup():
    """how far a checkpoint's numbers lie from the log on the first step after it, with the token positions of sampler and of trainer"""
    out = {}
    for name, file in (
        ("Tests-32B, first run, checkpoint 100", "0.0_100"),
        ("Tests-32B, second run, checkpoint 140", "0.02_140"),
        ("Coding-32B, checkpoint 100", "c10_100"),
    ):
        z = json.loads((LORA / f"results/check_{file}.json").read_text())
        ours = {who: z["ours"][how]["gap"] for who, how in (("positions of the sampler", "mixed"), ("positions of the trainer", "yarn"))}
        out[name] = ours | {"logged by the trainer": z["theirs"]["gap"]}
    save_json("positions.json", out)


def times():
    """seconds of every pass, from the logs of the machine"""
    clock = lambda s: sum(int(x) * y for x, y in zip(s[:8].split(":"), (3600, 60, 1)))
    out, last = [], None
    note = lambda name, checkpoint, many, seconds, speed: out.append(
        dict(file=name, checkpoint=int(checkpoint), responses=int(many), seconds=seconds, tokens_a_second=int(speed))
    )
    pass_ = r"(?:twice|served): run (\S+), (\d+) responses from step (\d+) on, seen by checkpoint (\d+).* (\d+) token passes"
    for x in (LORA / "results/log.txt").read_text().splitlines():
        if x[2:3] != ":" or x[5:6] != ":":
            continue
        if found := re.search(pass_, x):
            run, many, first, checkpoint, speed = found.groups()
            name = next(n for n, (r, f, _) in PASSES.items() if (r, f) == (run, int(first)))
            note(name, checkpoint, many, clock(x) - last, speed)
        last = clock(x)
    start = {}
    for x in (R32 / "results/log_r32.txt").read_text().splitlines():
        if found := re.search(r"(?:save|checkpoint) (\d+): on the card", x):
            start[found[1]] = clock(x)
        if found := re.search(r"(?:save|checkpoint) (\d+), part a: (\d+) responses, .* (\d+) tokens a second", x):
            checkpoint, many, speed = found.groups()
            note("repair32_recent", checkpoint, many, clock(x) - start[checkpoint], speed)
    save_json("times.json", out)


PARTS = dict(lora=lora, repair30=repair30, repair32=repair32, contest=contest, trainer=trainer, partings=partings, answers=answers)
PARTS |= dict(contest_log=contest_log, gradients=gradients, positions=checks_of_the_setup, times=times)

if __name__ == "__main__":
    for part in sys.argv[1:] or PARTS:
        PARTS[part]()
