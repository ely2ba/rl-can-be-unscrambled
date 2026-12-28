"""The files in data/false_logs, made from the tables and results in WORK.

    python make_data.py          -> data/false_logs/{r30-1,r30-2,r32}.npz, r32_accused.npz, words.json, judge_*.npz

The strengths themselves (how strongly the weights contradict a log about a word) are not copied: they lie in
experiments/exam/rehearsal, exam_result, exam_after_result and late/results. Here is what belongs to them: the words as
text, who holds them, the steps of the log, the logs from which everything was learned, the judge of the texts.

Reads the tables of older_runs.py, and further
    two_logs/<run>/learned.npz        learned_from_false_log.py
    two_logs/<run>/weights.npz        weights_of_steps.py
    judge/judge_<run>.npz             older_runs.py judge, judge_lora.py
    tokenizers/qwen3.json, olmo3.json, o200k_base.tiktoken   the public word lists of the models
Needs what older_runs.py needs. Five minutes, 0.6 GB of memory."""

import base64
import json
import shutil

from older_runs import EXPERIMENTS, RUNS, WORK
from base import hold, say
import numpy as np
from pick import pick
from tokenizers import Tokenizer
from twosums import Words

DATA = EXPERIMENTS.parent / "data" / "false_logs"
RESULTS = {  # where the strengths of a run lie, and which word list its tokens belong to
    "r30-1": ("exam/rehearsal/r30-1/twologs_C.npz", "qwen3"),
    "r30-2": ("exam/rehearsal/r30-2/twologs_C.npz", "qwen3"),
    "r32": ("exam/rehearsal/r32/twologs_C.npz", "qwen3"),
    "exam": ("exam_result/twologs_C.npz", "o200k"),
    "tests32": ("late/results/tests32_C.npz", "olmo3"),
    "run3": ("late/results/run3_C.npz", "olmo3"),
}


def used(run, t):
    """the responses that the trainer rewarded or punished: prompts whose responses did not all earn the same"""
    unequal = (t.S > 0) & (t.S < t.n8) if run.draw != "30-2" else (t.S > 0) & (t.p < 0.72)  # second run: at most 5 of 8 right
    return t.on & unequal


def counts(run, results):
    """by step: responses, those with a loss mask, successes among them, successes that were trained on; by word: responses
    that hold it, successes among them, and how many of the group still count as successes after the exchange (true log). By
    word only the steps count to which the test gives a weight: all of them but the first nine of Repair-32B"""
    words, steps = Words(run), []
    group = np.zeros((3, words.n), int)
    weight = np.array(json.loads(results.with_suffix(".json").read_text())["course"])[run.pieces()]
    for k in range(1, run.last + 1):
        t = run.step(k)
        if t is None:
            continue
        good = t.on & (t.r > 0.5)
        steps.append((k, t.N, t.on.sum(), good.sum(), (good & used(run, t)).sum()))
        if weight[k] > 0:
            P = hold(t, words.column, words.n) > 0
            group += np.stack([P[t.on].sum(0), P[good].sum(0), words.moved(t, P)[good].sum(0)])
    names = ("step", "responses", "with_mask", "successes", "successes_trained")
    by_word = ("holders", "holders_successes", "group_successes")
    return {n: np.array(v, np.int32) for n, v in (*zip(names, np.array(steps).T), *zip(by_word, group))}


def accused(run, results):
    """Repair-32B: the true logs of the second kind that the test accuses. Which failures hold these words, and to which
    repository does each of the failures belong?"""
    z = np.load(results)
    words = z["words"][z["H"] > 3]
    column = np.full(run.vocabulary, -1)
    column[words] = np.arange(len(words))
    holds, where = [], []
    for k in range(1, run.last + 1):
        t = run.step(k)
        failed = t.on & (t.r < 0.5)
        holds.append(hold(t, column, len(words))[failed] > 0)
        where.append(t.label[failed])
    names, number = np.unique(np.concatenate(where), return_inverse=True)
    holds = np.packbits(np.concatenate(holds).T, axis=1)
    return dict(words=words.astype(np.int32), holds=holds, repository=number.astype(np.int8), names=names.astype(str))


def texts():
    """the words of every list as text"""
    lists = {n: Tokenizer.from_file(str(WORK / "tokenizers" / f"{n}.json")) for n in ("qwen3", "olmo3")}
    lines = (WORK / "tokenizers" / "o200k_base.tiktoken").read_bytes().splitlines()
    o200k = {int(n): base64.b64decode(t).decode("utf-8", "replace") for t, n in (x.split() for x in lines if x)}
    out = {}
    for run, (file, name) in RESULTS.items():
        ids = np.load(EXPERIMENTS / file)["words"].tolist()
        out[run] = [o200k[i] for i in ids] if name == "o200k" else [lists[name].decode([i]) for i in ids]
    return out


def main():
    DATA.mkdir(parents=True, exist_ok=True)
    for name in RUNS:
        (run, _), results = pick(name), EXPERIMENTS / RESULTS[name][0]
        out = counts(run, results)
        for part in ("learned", "weights"):
            file = WORK / "two_logs" / name / f"{part}.npz"
            if file.exists():
                with np.load(file, allow_pickle=False) as z:
                    out |= {f"{part}_{k}": z[k] for k in z.files}
        np.savez_compressed(DATA / f"{name}.npz", **out)
        say(name, {k: v.shape for k, v in out.items()})
        if name == "r32":
            np.savez_compressed(DATA / "r32_accused.npz", **accused(run, results))
    (DATA / "words.json").write_text(json.dumps(texts(), ensure_ascii=False, separators=(",", ":")))
    for name in (*RUNS, "run3"):
        shutil.copyfile(WORK / "judge" / f"judge_{name}.npz", DATA / f"judge_{name}.npz")


if __name__ == "__main__":
    main()
