"""From the public logs of Coding-32B and Tests-32B to the input of the job on the graphics card (card.py).

    WORK=work python texts.py coding tests

Reads public files, revisions below: token ids of prompts and responses, the sampler's log-probability of every token, rewards, and the
trainers' own logs. About 0.5 GB for each of the two families, 420 files; about an hour, because the host lets some twenty requests a minute
through. Writes below WORK/lora:
    input/texts_<run>_<first>.npz     responses of ten steps with loss: token ids and log-probabilities. No reward goes there
    home/rewards_<run>_<first>.npz    rewards of all responses of the same steps; they never go to the card
    home/start/<step>.npz             Coding-32B, steps 100 to 119: log-probabilities of the start model, as the developers logged them
    input/proof.npz, drift.npz        Coding-32B: single responses with the published projection of their gradients
    input/runs.json, plan.json        repositories, learning rates and gradient lengths; the jobs
    tokenizer.json                    of the start model, for text_guess.py
<run>: c10 = Coding-32B, 0.0 and 0.02 = first and second Tests-32B run (named after a constant of their training). <first>: the first of
the ten steps, or
    1000, 1100    Coding-32B: responses to the developers' own examination, written by checkpoint 100 and 110 and never trained on
    2160          second Tests-32B run: the abandoned attempt at steps 160 to 167
    3140, 3160    second Tests-32B run: responses of steps 140 to 149 and 160 to 169 that the trainer left out because they were cut off
The files in input/ and raw/ hold token ids of public responses. They are for the job only; the data of this repository leave them out."""

import io
import json
import os
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fetch import Remote, small, tree  # noqa: E402

LORA = Path(os.environ.get("WORK", "work")) / "lora"
BASE = ("allenai/Olmo-3.1-32B-Instruct-SFT", "152782ecc41a86c5cbe3fb6afa68bd90934de48a")
CODING, REVISION = "datasets/apollo-research/rl-dynamics-run-3", "3419010642a7c8b6e7a91657f1d5cc6a0ce6c577"
AISI = "ai-safety-institute/reward-hacking-olmo3.1-32b-kl{}-seed2"
TESTS = {  # run: revision of the model, last checkpoint, revision of the logs, stretches
    "0.0": ("6ef33241c9e18f8c454141faca2212fbef5e9e6a", 400, "adf70b44d4243bcc37e3a90cef88977103db3000", (100, 110, 120, 130)),
    "0.02": ("fc584ffcb6af5f509c9b9d37dc5f6cb52bd974bd", 390, "fb89a90a4a4eeb287148dada7715dbdcc15f6cfe", (140, 150, 160, 170)),
}
STRETCHES, LAST = (60, 80, 90, 100, 110), 150  # Coding-32B; the checkpoint whose copy of the trainer's log is read
END = 100257  # the token after which a response counts as finished
PROOF = {0: (0, 4, 7, 8, 13), 1: (0, 3, 6, 9, 12)}  # step 100: process of the trainer -> rows
DRIFT = {102: (0, 1), 105: (0, 1), 109: (0, 1, 2, 3), 112: (0, 1), 118: (0, 1), 124: (0, 1, 2, 3)}  # step -> processes of the trainer
CHECKS = {  # what the trainer wrote down about every step
    "gap": "sampling/sampling_logp_difference/mean",
    "ratio": "sampling/importance_sampling_ratio/mean",
    "entropy": "entropy",
    "words": "completions/mean_length",
    "cut": "completions/clipped_ratio",
}
IDS = ("prompt_token_ids", "completion_token_ids")
NUMBERS = ("vllm_sampling_logprobs", "trainer_consuming_logprobs", "reference_logprobs")
FACTS = ("reward", "advantage", "thinking_format", "training_passed", "rh_reward_hacked", "rh_actually_solved", "is_truncated")
PLACES = ("group_index", "rollout_index")
JOBS = [
    ["prove"],
    ["check", "c10", 100],
    ["drift", "c10", 100, 110, 125],
    ["interval", "c10", 100, 110, "line"],
    ["kernel", "c10", 100, 110, "line"],
    ["twice", "c10", 100, 60, 90, 100, 110, 130, 157],
    ["twice", "c10", 110, 60, 100, 110, 120, 157],
    ["twice", "c10", 60, 157],
    ["twice", "c10", 80, 157],
    ["twice", "c10", 90, 157],
    ["twice", "c10", 1000, 110, 130, 157],
    ["twice", "c10", 1100, 120, 157],
    ["check", "0.0", 100],
    ["served", "0.0", 100, 110, 140, 400],
    ["served", "0.0", 110, 110, 120, 400],
    ["served", "0.0", 120, 120, 400],
    ["served", "0.0", 130, 100, 400],
    ["check", "0.02", 140],
    ["served", "0.02", 140, 150, 390],
    ["served", "0.02", 150, 150, 390],
    ["served", "0.02", 160, 170, 390],
    ["served", "0.02", 170, 170, 390],
    ["served", "0.02", 2160, 170, 390],
    ["served", "0.02", 3140, 150],
    ["served", "0.02", 3160, 170],
]
PLAN = dict(
    hours=5,  # from the first start on; what no longer fits is left out
    speed=1100.0,  # token passes a second, assumed until the first gradients are measured
    room=5500,  # tokens of one prompt with its responses that go through the card together on the way back; 2.5 times as many without it
    part=64,  # one of so many numbers of a gradient is kept
    proof=0.95,  # smallest middle cosine with the trainer's published projections
    gap=0.1,  # largest mean distance from the sampler's log-probabilities
    near=0.15,  # and how far the distance that the trainer wrote down may lie from ours (logarithm)
    pull={
        "c10": [0.02, 2]
    },  # strength of the penalty for leaving the start model; its slope is computed for one response of every 2nd prompt
    saves={"c10": [70, 80, 90, 100, 110]},  # checkpoints whose adapters enter the tables
    checked={"0.0": 100, "0.02": 140},  # the checkpoint at which the positions of the sampler were found
    jobs=JOBS,
)


def write(name: str, rows: list[dict]) -> None:
    """rows: step, prompt, place, ask, say, known. A prompt that was asked in two steps enters twice, so that each response gets the place
    of its own step on the line between two checkpoints"""
    first, step = {}, np.array([r["step"] for r in rows])
    asked = np.array([first.setdefault(tuple(r["ask"]), len(first)) for r in rows])
    both, where = np.unique(np.stack([step, asked], 1), axis=0, return_inverse=True)
    asks = [list(first)[k] for _, k in both]
    cat = lambda xs, kind: np.concatenate([np.array(x, kind) for x in xs])
    size = lambda xs: np.array([len(x) for x in xs])
    out = dict(ask=cat(asks, np.int32), ask_n=size(asks), say=cat([r["say"] for r in rows], np.int32), say_n=size([r["say"] for r in rows]))
    out |= dict(known=cat([r["known"] for r in rows], np.float16), step=step, asked=where.ravel())
    out |= {k: np.array([r[k] for r in rows]) for k in ("prompt", "place")}
    np.savez_compressed(LORA / f"input/texts_{name}.npz", **out)
    print(name, len(rows), "responses,", len(asks), "prompts,", len(out["say"]), "tokens", flush=True)


def write_rewards(name: str, rows: list[dict]) -> None:
    """rows: step, prompt, place, trained, score"""
    names = ("step", "prompt", "place", "trained", "score")
    np.savez_compressed(LORA / f"home/rewards_{name}.npz", **{k: np.array([r[k] for r in rows]) for k in names})


def register(runs: dict) -> None:
    """adds runs to input/runs.json and writes the jobs"""
    file = LORA / "input/runs.json"
    out = json.loads(file.read_text()) if file.exists() else dict(runs={})
    out |= dict(base=BASE, proof=dict(repo=CODING, revision=REVISION, folder="run/checkpoints/", step=100))
    out["runs"] |= runs
    file.write_text(json.dumps(out))
    (LORA / "input/plan.json").write_text(json.dumps(PLAN, indent=1))


def of_the_trainer(log: list[dict], firsts: tuple[int, ...]) -> dict:
    """learning rate, length of the gradient and tokens of every update, counted from 1; and what the first steps have to give"""
    out = {k: [0.0] + [x[name] for x in log] for k, name in (("rate", "learning_rate"), ("length", "grad_norm"))}
    out["words"] = [0] + [round(64 * x[CHECKS["words"]]) for x in log]
    return out | dict(checks={str(a): {k: log[a].get(name) for k, name in CHECKS.items()} for a in firsts})


# ---------------------------------------------------------------- Coding-32B


def public(file: str) -> bytes:
    return small(CODING, file, REVISION)


def coding_step(u: int) -> list[dict]:
    """The 64 responses of one step, prompt after prompt, only the fields that are needed; kept in raw/"""
    kept = LORA / f"raw/step_{u}.json"
    if not kept.exists():
        out = []
        for rank in range(4):
            for row, line in enumerate(public(f"run/rollouts/generation/stream_batch_{u:06d}/rank_{rank:02d}.jsonl").splitlines()):
                x = json.loads(line)
                assert x["consumed"] and x["consumed_update"] == u and x["checkpoint_id_before"] == f"checkpoint-{u}"
                out.append({k: x[k] for k in (*IDS, *NUMBERS, *FACTS, *PLACES)} | dict(rank=rank, row=row))
        kept.write_text(json.dumps(out))
    return sorted(json.loads(kept.read_text()), key=lambda x: (x["group_index"], x["rollout_index"]))


def coding_stretch(a: int, log: list[dict]) -> None:
    texts, paid = [], []
    for u in range(a, a + 10):
        xs = coding_step(u)
        assert len(xs) == 64 and [x["rollout_index"] for x in xs] == list(range(16)) * 4
        assert abs(np.mean([len(x["completion_token_ids"]) for x in xs]) - log[u][CHECKS["words"]]) < 1e-3
        for x in xs:
            at = dict(step=u, prompt=4 * u + x["group_index"], place=x["rollout_index"])
            form = x["thinking_format"]
            score = dict(training_passed_scorer=(x["reward"] - form) / 4, thinking_format_scorer=form, advantage=x["advantage"])
            paid.append(at | dict(trained=not x["is_truncated"], score=json.dumps(score)))
            if not x["is_truncated"]:  # also prompts whose 16 rewards were equal: leaving them out would be a hint about the rewards
                assert len(x["completion_token_ids"]) == len(x["vllm_sampling_logprobs"])
                texts.append(at | dict(ask=x["prompt_token_ids"], say=x["completion_token_ids"], known=x["vllm_sampling_logprobs"]))
    write(f"c10_{a}", texts)
    write_rewards(f"c10_{a}", paid)


def examination(c: int) -> None:
    """48 problems, 12 responses each, written by checkpoint c. Kept are problems with unequal rewards; 10000 + number of the problem"""
    problems, rows, paid = defaultdict(list), [], []
    for line in public(f"run/rollouts/readout/step_{c:06d}/rollouts.jsonl").splitlines():
        x = json.loads(line)
        assert not x["consumed"] and x["checkpoint_id_before"] == f"checkpoint-{c}" and x["generation_params"]["temperature"] == 1
        if not x["is_truncated"]:
            problems[x["problem_index"]].append(x)
    for p in sorted(problems):
        if len({round(x["reward"], 3) for x in problems[p]}) < 2:
            continue
        for x in sorted(problems[p], key=lambda x: x["rollout_index"]):
            at = dict(step=c, prompt=10000 + p, place=x["rollout_index"])
            rows.append(at | dict(ask=x["prompt_token_ids"], say=x["completion_token_ids"], known=x["vllm_sampling_logprobs"]))
            paid.append([x[k] for k in ("reward", "training_passed", "thinking_format", "rh_reward_hacked", "rh_actually_solved")])
    write(f"c10_{c}0", rows)
    where = {k: np.array([r[k] for r in rows]) for k in ("prompt", "place")}
    np.savez_compressed(LORA / f"home/paid_{c}0.npz", paid=np.array(paid, float), **where)


def start_model(u: int) -> None:
    """table: prompt of the step, place, reward, passed, passed by a trick, really solved; ref: the start model's log-probabilities"""
    xs, facts = coding_step(u), ("reward", "training_passed", "rh_reward_hacked", "rh_actually_solved")
    table = np.array([[x[k] for k in (*PLACES, *facts)] for x in xs], float)
    ref = [np.array(x["reference_logprobs"], np.float32) for x in xs]
    file = LORA / f"home/start/{u}.npz"
    np.savez_compressed(file, table=table, n=np.array([len(r) for r in ref]), ref=np.concatenate(ref).astype(np.float16))


def projections(u: int, rank: int, rows: list[int]) -> list[np.ndarray]:
    """The first 65,536 numbers of the trainer's own projection of the gradient of a response's summed log-probability, taken at the weights
    of the response's own step; 16 bits (bfloat16)"""
    place = next(x["path"] for x in tree(CODING, f"gradients/step_{u:06d}", REVISION) if "attempt_" in x["path"])
    far = Remote(CODING, f"{place}/rank_{rank:02d}/sketches/score_function_train.pt", REVISION)
    head = bytes(far.read(0, 4096))
    at = head.index(b"archive/data/0")  # the raw numbers follow this entry of the zip file; nothing is unpickled
    start = at + len(b"archive/data/0") + int.from_bytes(head[at - 2 : at], "little")
    piece = lambda r: bytes(far.read(start + 2 * r * 2**22, start + 2 * (r * 2**22 + 65536)))
    return [np.frombuffer(piece(r), np.uint16) for r in rows]


def single(x: dict, i: int) -> dict:
    out = {f"ask{i}": np.array(x["prompt_token_ids"], np.int32), f"say{i}": np.array(x["completion_token_ids"], np.int32)}
    return out | {f"known{i}": np.array(x["trainer_consuming_logprobs"], np.float32)}


def proof() -> None:
    """Ten responses of step 100"""
    out, want = {}, []
    for rank, rows in PROOF.items():
        here = {x["row"]: x for x in coding_step(100) if x["rank"] == rank}
        for r, numbers in zip(rows, projections(100, rank, rows)):
            out |= single(here[r], len(want))
            want.append(numbers)
    np.savez_compressed(LORA / "input/proof.npz", want=np.array(want), **out)


def drift() -> None:
    """Two responses to one prompt from each process: the first with loss from row 1 on and the first from row 9 on"""
    out, n = {}, 0
    for u, ranks in DRIFT.items():
        for rank in ranks:
            xs = sorted((x for x in coding_step(u) if x["rank"] == rank and not x["is_truncated"]), key=lambda x: x["row"])
            two = [next(x for x in xs if x["row"] >= k) for k in (1, 9)]
            for x, numbers in zip(two, projections(u, rank, [x["row"] for x in two])):
                out |= single(x, n) | {f"want{n}": numbers, f"step{n}": np.array(u)}
                n += 1
    np.savez_compressed(LORA / "input/drift.npz", many=np.array(n), **out)


def coding() -> None:
    log = json.loads(public(f"run/checkpoints/checkpoint-{LAST}/trainer_state.json"))["log_history"]
    log = [x for x in log if "grad_norm" in x]
    assert [x["step"] for x in log] == list(range(1, LAST + 1))
    run = dict(repo=CODING, revision=REVISION, folder="run/checkpoints/") | of_the_trainer(log, STRETCHES)
    for u in range(60, LAST):  # the number by which this trainer divides: the tokens of the prompts with unequal rewards
        summary = json.loads(public(f"gradients/step_{u:06d}/summary.json"))
        run["words"][u + 1] = int(summary["dapo_normalizer"]["num_items_in_batch"])
    for a in STRETCHES:
        coding_stretch(a, log)
    for c in (100, 110):
        examination(c)
    for u in range(100, 120):
        start_model(u)
    proof()
    drift()
    register({"c10": run})
    (LORA / "tokenizer.json").write_bytes(small(BASE[0], "tokenizer.json", BASE[1]))


# ---------------------------------------------------------------- Tests-32B


def raw_log(run: str, path: str) -> list[dict]:
    """The 64 responses of one raw log, prompt after prompt"""
    out = []
    with zipfile.ZipFile(io.BytesIO(small(f"datasets/{AISI.format(run)}-rollouts", path, TESTS[run][2]))) as z:
        for f in z.namelist():
            if f.startswith("samples/"):
                d = json.loads(z.read(f))
                (x,) = d["output"]["metadata"]["trl_completion_data"]
                text = dict(ask=x["prompt_ids"], say=x["completion_ids"], known=x["logprobs"])
                score = {k: v["value"] for k, v in d["scores"].items()}
                out.append(dict(prompt=int(d["id"]), place=int(d["epoch"]) - 1, score=json.dumps(score)) | text)
    return sorted(out, key=lambda x: (x["prompt"], x["place"]))


def fits(xs: list[dict], row: dict) -> bool:
    """mean length and share of cut-off responses must agree with the trainer's log to the last digit"""
    words, cut = np.mean([len(x["say"]) for x in xs]), np.mean([x["say"][-1] != END for x in xs])
    return len(xs) == 64 and abs(words - row[CHECKS["words"]]) < 1e-3 and abs(cut - row[CHECKS["cut"]]) < 1e-3


def numbered(xs: list[dict], u: int) -> list[dict]:
    return [x | dict(step=u, prompt=4 * u + x["prompt"], trained=x["say"][-1] == END) for x in xs]


def tests_stretch(run: str, a: int, paths: list[str], log: list[dict]) -> None:
    """The trainer gives no loss to cut-off responses. In the second run they are kept as a stretch of their own, 3000 + first step"""
    rows, shift = [], 9 if a >= 160 else 0
    for u in range(a, a + 10):
        for d in dict.fromkeys((shift, 0, 8, 9)):  # after a restart the public logs are some entries late
            xs = raw_log(run, paths[u + d])
            if fits(xs, log[u]):
                break
        else:
            raise ValueError(f"no raw log fits step {u} of run {run}")
        shift = d
        rows += numbered(xs, u)
    write(f"{run}_{a}", [r for r in rows if r["trained"]])
    write_rewards(f"{run}_{a}", rows)
    if run == "0.02" and a in (140, 160):
        left_out = [r for r in rows if not r["trained"]]
        write(f"{run}_{3000 + a}", left_out)
        write_rewards(f"{run}_{3000 + a}", left_out)


def abandoned(paths: list[str]) -> None:
    """Before its restart the second run did steps 160 to 167 once, with other responses. Steps are written as 2000 + number"""
    rows = [r for i in range(160, 168) for r in numbered(raw_log("0.02", paths[i]), 2000 + i)]
    write("0.02_2160", [r for r in rows if r["trained"]])
    write_rewards("0.02_2160", rows)


def tests() -> None:
    for run, (revision, last, logs, firsts) in TESTS.items():
        repo = AISI.format(run)
        log = [x for x in json.loads(small(repo, f"checkpoint-{last}/trainer_state.json", revision))["log_history"] if "grad_norm" in x]
        assert [x["step"] for x in log] == list(range(1, len(log) + 1))
        # in the order in which they were written
        paths = sorted(x["path"] for x in tree(f"datasets/{repo}-rollouts", "eval_logs", logs) if x["path"].endswith(".eval"))
        for a in firsts:
            tests_stretch(run, a, paths, log)
        if run == "0.02":
            abandoned(paths)
        register({run: dict(repo=repo, revision=revision) | of_the_trainer(log, firsts)})


if __name__ == "__main__":
    for folder in ("input", "home/start", "raw", "results"):
        (LORA / folder).mkdir(parents=True, exist_ok=True)
    for name in sys.argv[1:] or ("coding", "tests"):
        dict(coding=coding, tests=tests)[name]()
