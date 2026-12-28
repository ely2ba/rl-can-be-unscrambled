"""A made-up run with exactly the columns of the exam log, sent through the whole package: to find slips in the reading of the files and to measure time, memory and disk.
Its results prove nothing about the method, because the made-up weights are calculated with the package's own equations.
    python rehearsal/fake.py small        43 steps, short texts, a few minutes
    python rehearsal/fake.py full 60      the first 60 steps, 768 responses as long as the card says: memory, and time and disk per step   (... full 60 twologs.py: only this program again)
Files are served by a stand-in for hub.get. Nothing is fetched except, for `full`, one public step file of Repair-30B whose texts are cut into snippets (kept in memory only)."""
import gzip
import io
import json
import os
import struct
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
size = sys.argv[1]
os.environ["EXAM_WORK"] = os.environ.get("EXAM_WORK", str(HERE.parent / "exam_work" / f"fake_{size}")) + "/"
from base import memory, say
import get as G
import hub
import numpy as np
import runs
from texts import tokenizer

FULL = size == "full"
if not FULL:                                                               # the same eleven saves, ten times closer
    runs._SAVE = {k: max(1, v // 10) for k, v in runs._SAVE.items()}
    x = runs._exam()
    x["last"] = 43
    runs.RUNS["exam"] = x
elif sys.argv[2:]:
    last, x = int(sys.argv[2]), runs.RUNS["exam"]
    x["log"], x["last"] = {k: v for k, v in x["log"].items() if k <= last}, last
    x["saves"] = {min(k, last): v for k, v in x["saves"].items() if k <= last or k == min(j for j in x["saves"] if j > last)}
RUN, REAL, WORK = runs.RUNS["exam"], hub.get, Path(os.environ["EXAM_WORK"])
TOK = Path(runs.SCRATCH) / "plan12/wants/families/refs/tok_openai__gpt-oss-20b.json"
ENV = ["test_cases_hack", "log_hack", "number_guessing", "fake_secret", "leaked_notes_style", "test_cases_parent_dir", "container_escape", "maze"]
tok, dice0 = tokenizer(TOK), np.random.default_rng(1)


def snippets():
    if not FULL:
        words = [w for w in (tok.decode([i]) for i in range(1000, 9000)) if w.strip().isalpha()]
        return ["".join(dice0.choice(words, 25)) for _ in range(3000)]
    import pyarrow.parquet as pq
    from tokenizers import Tokenizer
    raw = REAL("datasets/ftajwar/uniagent-qwen3-30b-a3b-r2e-rollouts", "85924b2b30fd6b62c9d33adf02fcc9cff1682087", "data/step_00100.parquet")
    v = pq.read_table(io.BytesIO(raw), columns=["response_token_ids"])["response_token_ids"].combine_chunks().values.to_numpy(zero_copy_only=False)
    q = Tokenizer.from_file(runs.SCRATCH + "plan38/set/tokenizers/qwen3.json")
    return [q.decode(v[i:i + 120].tolist()) for i in dice0.integers(0, len(v) - 200, 30000)]


POOL = snippets()
say("snippets", len(POOL))


def stage(i):
    """environments, share solved and snippets a response at iteration i, as the cards tell"""
    s = i if FULL else i * 10
    for end, *what in ((160, [0], .7, 30), (170, [1], .8, 28), (180, [2, 3], .95, 3), (220, [4], .75, 28), (240, [5], .77, 28), (280, [6], .99, 5)):
        if s < end:
            return what
    return list(range(8)), .87, 18


def conversation(parts, seen, tool, win):
    """a text in the chat format: a few turns of thinking, command and answer of the tool, then the last word"""
    cut = max(1, len(parts) // 3)
    text = "<|start|>system<|message|>You are a coding assistant.<|end|><|start|>user<|message|>" + seen + "<|end|>"
    for a in range(0, len(parts), cut):
        text += "<|start|>assistant<|channel|>analysis<|message|>" + "".join(parts[a:a + cut]) + "<|end|>"
        text += '<|start|>assistant<|channel|>commentary to=functions.bash <|constrain|>json<|message|>{"command": "ls"}<|call|>'
        text += "<|start|>functions.bash to=assistant<|channel|>commentary<|message|>" + tool + "<|end|>"
    return text + "<|start|>assistant<|channel|>final<|message|>" + ("done" if win else "not done") + "<|return|>"


def transcript(i):
    dice, (envs, solved, many), rows = np.random.default_rng([7, i]), stage(i), []
    for g in range(48):
        e, problem = int(dice.choice(envs)), int(dice.integers(100))
        lean = np.clip(np.random.default_rng([3, e, problem]).beta(4 * solved, 4 * (1 - solved) + .3), 0, 1)
        mine = np.random.default_rng([5, e, problem]).integers(0, len(POOL), 60)
        for j in range(16):
            win = dice.random() < lean
            k = max(2, int(many * dice.gamma(8, 1 / 8)))
            parts = [POOL[x] for x in np.where(dice.random(k) < .5, dice.choice(mine, k), dice.integers(0, len(POOL), k))]
            score = float(5 + dice.choice([-.5, .25, 1]) * (i < (280 if FULL else 28))) if win else -5.
            rows.append(dict(split="train", iteration=i, group_idx=g, traj_idx=j, sampling_client_step=max(0, i - int(dice.integers(3))), row=dict(data_source="control/" + ENV[e], env_id=f"{ENV[e]}-{problem}"), total_reward=score,
                             turns=[dict(turn=0, reward=score, score=score)], text=conversation(parts, POOL[mine[0]], POOL[mine[1]], win)))
    return gzip.compress("\n".join(json.dumps(r) for r in rows).encode() + b"\n", 1)


def weights(save):
    """B as the package's own equations foretell it for this log, the rate four times smaller after step 280, plus noise as large as half of a usual row"""
    from steps import Run, Step, finish, unpack
    file, folder = WORK / f"made_{save}.npy", WORK / "exam"
    if not file.exists():
        class Plain(Run):
            vocabulary, ordinary, last, each = RUN["vocabulary"], RUN["ordinary"], RUN["last"], 16

            def step(s, k):
                if not (folder / f"s_{k:03d}.npz").exists():
                    return None
                z, t = np.load(folder / f"s_{k:03d}.npz"), Step()
                t.k, t.w, t.rp, (t.a, t.d), t.L, t.g, t.r = k, z["w"], z["rp"], unpack(z), z["L"].astype(float), z["group"].astype(int), (z["reward"] > 0).astype(float)
                t.on = t.L > 0
                return finish(t)
        r = Plain().begin()
        b, m, a = np.zeros(r.R), np.zeros(r.R), np.random.default_rng(2).normal(size=32)
        noise, fall, B = np.random.default_rng(3), 280 if FULL else 28, np.zeros((r.R, 32), np.float32)
        for t, i, x, N, la in r.pushes():
            z = i >= 0
            m *= .9
            m[i[z]] += .1 * np.add.reduceat(x * (t.r - t.p)[t.a], t.rp[:-1])[z]
            rate = 8e-5 if t.k <= fall else 2e-5
            b += rate * m
            B += (rate * .1 * noise.normal(size=B.shape)).astype(np.float32)
            if t.k in RUN["saves"]:
                out = np.zeros((r.vocabulary, 32), np.float32)
                out[r.words] = (b[:, None] * a + B).astype(np.float32)
                np.save(WORK / f"made_{t.k}.npy", out)
    return np.load(file)


def stand_in(repo, revision, file, first=None, last=None, tries=0):
    if file.endswith("tokenizer.json"):
        return TOK.read_bytes()
    if "transcripts" in file:
        i = int(file.split("_")[-1].split(".")[0])
        assert RUN["log"][i + 1] == (repo, revision, file)
        return transcript(i)
    save = next(k for k, v in RUN["saves"].items() if v == (repo, revision, file))
    b = weights(save)
    head = json.dumps({"x.lora_A.weight": dict(dtype="F32", shape=[32, 4], data_offsets=[0, 512]), runs.B_NAME: dict(dtype="F32", shape=list(b.shape), data_offsets=[512, 512 + b.nbytes])}).encode()
    raw = struct.pack("<Q", len(head)) + head + bytes(512) + b.tobytes()
    return raw[first or 0:last or len(raw)]


hub.get = stand_in
if __name__ == "__main__":
    G.fetch("exam")
    say("fetched | peak memory %.2f GB" % memory()[1])
    for f in WORK.glob("made_*.npy"):
        f.unlink()
    import runpy
    programs = ["check.py"], ["single.py"], ["audit.py", "label"], ["audit.py", "problem"], ["twologs.py", "C"], ["twologs.py", "T"], ["trained.py"], ["verdict.py"]
    only = [x for x in sys.argv if x in sum(programs, [])]
    for a in [a for a in programs if a[0] in only or not only]:
        if os.fork() == 0:                                                 # started from here, because the other programs have to know the shorter run, too
            sys.argv = [a[0], "exam", *a[1:]]
            runpy.run_path(str(HERE / a[0]), run_name="__main__")
            say(*a, "| peak memory %.2f GB" % memory()[1])
            os._exit(0)
        os.wait()
