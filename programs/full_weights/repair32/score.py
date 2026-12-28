"""The blind reading of Repair-32B against the trainer's rewards, point by point as score_plan.txt had said before.

    python score.py            needs only this repository, numpy, ten seconds

Reads experiments/blind_reading/reading.npz, sched.npz and pay_*.npz (sealed) and data/full_weights/repair32.npz (from the trainer's
batch files).
Prints what the README of experiments/blind_reading reports. Writes nothing."""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from checks.base import npz, pairs  # noqa: E402

t, z = npz(ROOT / "data/full_weights/repair32.npz"), npz(ROOT / "experiments/blind_reading/reading.npz")
s = npz(ROOT / "experiments/blind_reading/sched.npz")
number, step, cut, reward = t["number"], t["step"].astype(int), t["cut_off"], t["reward"].astype(int)
assert np.array_equal(number, z["number"])
prompt, used = number // 8, step > 0

said_used, said_step = s["used"][number], s["step"][number]
print("ORDER  responses that a step used:", used.sum(), "| named as used:", said_used.sum())
print("       named and really used:", (used & said_used).sum(), "with the right step:", (used & said_used & (said_step == step)).sum())
print(
    "       named too much:",
    (said_used & ~used).sum(),
    "| missed:",
    (used & ~said_used).sum(),
    "all in step",
    np.unique(step[used & ~said_used]),
)

successes = np.bincount(prompt[used], reward[used], prompt.max() + 1)[prompt].astype(int)
print("RULE   used = reward minus the mean of the other seven:", bool((t["sevenths"][used] == (8 * reward - successes)[used]).all()))
print("       cut-off responses that passed the tests after all:", (reward[used & cut] == 1).sum(), "of", (used & cut).sum())

inside = used & (step <= 179)
trained = inside & ~cut & (successes > 0) & (successes < 8)
print("TRAINED ON  (completed, and the eight responses to the prompt were not all alike)")
for k, name in enumerate(["open", "trained on", "not trained on", "cut off, not trained on", "prompt thrown away"]):
    q = inside & (z["state"] == k)
    print(f"       said {name:24s} {q.sum():6d}: trained on {(q & trained).sum():6d}, not {(q & ~trained).sum():6d}")

p, late, far = z["p_right"].astype(float), step >= 20, np.full(number.max() + 1, np.nan)
for file in (ROOT / "experiments/blind_reading").glob("pay_*.npz"):
    pay = npz(file)
    far[pay["num"]] = pay["far0_ps"]  # the same responses, read from two checkpoints of another part of the run
read = inside & ~cut & np.isfinite(p)
print("PAIRS  of two completed responses to a prompt with different rewards: the better one is read higher (forecast 0.97)")
for name, v, q in (
    ("all steps", p, read),
    ("steps 20 to 179", p, read & late),
    ("steps 1 to 19", p, read & ~late),
    ("steps 20 to 179, free reading (Section 3 alone)", z["raw"], read & late),
    ("steps 20 to 179, if cut-off ones may have passed", z["p_right_if_cutoff_have_own_result"], read & late),
    ("steps 20 to 179, checkpoints of another part", far[number], read & late),
):
    right, many = pairs(v[q], reward[q], prompt[q])
    print(f"       {name:50s} {right / many:.4f} of {many:,}")

q = read & late & trained
said, sure = p > 0.5, (p > 0.9) | (p < 0.1)
print("SINGLE RESPONSES  of prompts that were trained on, steps 20 to 179")
print(f"       named rightly as success or failure: {(said == (reward == 1))[q].mean():.3f} of {q.sum():,} (forecast 0.92)")
print(
    f"       the certain ones, chance above 0.9 or below 0.1: {(said == (reward == 1))[q & sure].mean():.3f} of {(q & sure).sum():,} (forecast 0.99)"
)
for low, high in ((0, 0.02), (0.02, 0.1), (0.1, 0.3), (0.3, 0.5), (0.5, 0.7), (0.7, 0.9), (0.9, 0.98), (0.98, 1.01)):
    g = q & (p >= low) & (p < high)
    print(f"       chance of a success {low:.2f} to {min(high, 1):.2f}: {g.sum():5d} responses, {reward[g].mean():.3f} succeeded")
