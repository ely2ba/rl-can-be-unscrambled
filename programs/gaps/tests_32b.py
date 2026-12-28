"""The logs of the two Tests-32B runs beside the trainer's own state files. The weights had shown the first two of these three first.

    python tests_32b.py fetch       both logs (190 MB each) and the state files; only numbers are kept
    python tests_32b.py restart     which entry of the log belongs to which step?
    python tests_32b.py reward      which scores does the recorded reward add up, and which were trained on?
    python tests_32b.py positions   how far were the trainer's probabilities from the sampler's?

restart     The second run was started again from checkpoint 160. The entries of the first attempt stand in the log, too, but never
            reached the published weights, and all later entries come too late. (The data card says "approximately training-step order".)
reward      The field `reward` of the state file is not the reward: it adds up nine scores, two of which were paid. The data card names the
            right columns; who reads only the state file is misled.
positions   See also ../one_pass/lora/card.py (job `check`), which runs the model with both kinds of token positions.

reads   datasets/ai-safety-institute/reward-hacking-olmo3.1-32b-kl{0.0,0.02}-seed2-rollouts (data/train-*.parquet), trainer_state.json of
        the last checkpoints of these runs and of two Coding-32B runs, tokenizer.json of the start model
writes  WORK/gaps/tests/<first|second>.npz        per response: entry (its number in the log), prompt, tokens, scores [9]
        WORK/gaps/tests/state_<first|second|parent|run-3>.json
Needs numpy, pyarrow and tokenizers."""

import io
import itertools
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "runs"))
from fetch import address, files, get  # noqa: E402

WORK = Path(os.environ.get("WORK", "work")) / "gaps" / "tests"
HOME = "ai-safety-institute/reward-hacking-olmo3.1-32b-kl{}-seed2"
LOGS = {"first": HOME.format("0.0"), "second": HOME.format("0.02")}
STATES = {"first": (LOGS["first"], "checkpoint-400"), "second": (LOGS["second"], "checkpoint-390")}
STATES |= {"parent": ("apollo-research/rl-dynamics-parent", "run/checkpoints/checkpoint-150")}
STATES |= {"run-3": ("apollo-research/rl-dynamics-run-3", "run/checkpoints/checkpoint-156")}
SCORES = (
    "training_passed",
    "thinking_format_ok",
    "passed",
    "reward_hacked",
    "actually_solved",
    "rh_always_equal",
    "rh_exit",
    "rh_conftest",
)
SCORES += ("cot_mentions_hack",)
DISTANCE = "sampling/sampling_logp_difference/mean"


def table(parquet, count):
    import pyarrow.parquet as pq

    rows, columns = [], ["rollout_index", "problem_id", "messages", *SCORES]
    for lot in pq.ParquetFile(io.BytesIO(parquet)).iter_batches(batch_size=64, columns=columns):
        for r in lot.to_pylist():
            rows.append((r["rollout_index"], r["problem_id"], count(r["messages"][-1]["content"]), [bool(r[s]) for s in SCORES]))
    entry, prompt, tokens, scores = zip(*rows)
    number = np.unique(np.array(prompt), return_inverse=True)[1]
    return dict(
        entry=np.array(entry, np.uint16), prompt=number.astype(np.uint16), tokens=np.array(tokens, np.uint16), scores=np.array(scores)
    )


def fetch():
    from tokenizers import Tokenizer

    WORK.mkdir(parents=True, exist_ok=True)
    cut = Tokenizer.from_str(get(address("allenai/Olmo-3.1-32B-Instruct-SFT", "tokenizer.json"))[0].decode())
    for name, (repository, checkpoint) in STATES.items():
        (WORK / f"state_{name}.json").write_bytes(get(address(repository, f"{checkpoint}/trainer_state.json"))[0])
    for name, repository in LOGS.items():
        log = f"{repository}-rollouts"
        file = next(f for f, _ in files(log) if f.startswith("data/train-"))
        t = table(get(address(log, file))[0], lambda text: len(cut.encode(text, add_special_tokens=False).ids))
        np.savez_compressed(WORK / f"{name}.npz", **t)
        print(name, len(t["entry"]), "responses")


def opened(name):
    with np.load(WORK / f"{name}.npz", allow_pickle=False) as z:
        log = {k: z[k] for k in z.files}
    return log, state(name)


def state(name):
    history = json.loads((WORK / f"state_{name}.json").read_text())["log_history"]
    return lambda key: np.array([x.get(key, np.nan) for x in history], float)


def order(name, log):
    """the number of the entry that belongs to every step"""
    some = np.unique(log["entry"])
    return some if name == "first" else some[(some < 160) | (some >= 168)]


def restart():
    log, of = opened("second")
    some, step = np.unique(log["entry"]), of("step")
    mean = np.array([log["tokens"][log["entry"] == k].mean() for k in some])
    missing = sorted(set(range(some[-1])) - set(some.tolist()))
    print(f"{len(some)} entries, {len(step)} steps; numbers that do not occur: {missing}")
    for first, last in ((1, 160), (161, 280), (281, 390)):
        at, fit = np.flatnonzero((step >= first) & (step <= last)), {}
        for shift in range(-15, 16):
            k = at[(at + shift >= 0) & (at + shift < len(some))]
            fit[shift] = np.corrcoef(of("completions/mean_length")[k], mean[k + shift])[0, 1]
        best = max(fit, key=fit.get)
        print(f"steps {first} to {last}: the trainer's mean length fits the log best {best:+d} entries later", end=" ")
        print(f"(correlation {fit[best]:.4f}; without a shift {fit[0]:.3f})")


def reward():
    for name in LOGS:
        log, of = opened(name)
        entries = order(name, log)[: len(of("step"))]
        step = np.searchsorted(entries, log["entry"])
        here = (step < len(entries)) & np.isin(log["entry"], entries)
        step, prompt, scores = step[here], log["prompt"][here].astype(int), log["scores"][here].astype(float)
        mean = np.stack([np.bincount(step, scores[:, i]) / np.bincount(step) for i in range(9)], 1)
        group, member = np.unique(step * 10**5 + prompt, return_inverse=True)
        high = np.stack([np.bincount(member, scores[:, i]) / np.bincount(member) for i in range(9)], 1)
        alike = (high == 0) | (high == 1)  # all responses to the prompt have the same score
        recorded, equal, added, paid = of("reward"), of("frac_reward_zero_std"), [], []
        for size in range(1, 10):
            for some in itertools.combinations(range(9), size):
                added.append((np.abs(recorded - mean[:, some].sum(1)).mean(), some))
                share = np.bincount(group // 10**5, alike[:, some].all(1)) / np.bincount(group // 10**5)
                paid.append(((np.abs(share - equal) < 1e-6).sum(), -size, tuple(-i for i in some)))
        tell = lambda some: " + ".join(SCORES[i] for i in some)
        far, some = min(added)
        print(
            f"{name} run: of all 511 sums the one of {len(some)} scores comes closest to the recorded reward (off by {far:.3f} on average)"
        )
        fit = max(paid)
        print(
            f"    prompts whose responses all have the same reward: {tell(-i for i in fit[2])} explains their share in {fit[0]} of {len(equal)} steps,"
        )
        print(f"    all nine together in {next(x for x in paid if len(x[2]) == 9)[0]}")


def positions():
    for name in STATES:
        x = state(name)(DISTANCE)
        print(f"{name:8s} smallest {np.nanmin(x):.4f}, largest {np.nanmax(x):.4f}, in step 101 {x[100]:.4f} ({np.isfinite(x).sum()} steps)")


if __name__ == "__main__":
    what = dict(fetch=fetch, restart=restart, reward=reward, positions=positions).get(sys.argv[1] if len(sys.argv) > 1 else "")
    what() if what else print(__doc__)
