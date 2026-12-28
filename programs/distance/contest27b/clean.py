"""Contest-27B: up to which step is a run clean? Told from the log alone. A module.

A run is clean up to the last step before the first of these two:
 drift: the trainer's own curve of the distance between sampler and trainer (actor/ppo_kl) is above 0.01 for the first time;
 falling apart: the share of right responses to solvable prompts (those whose tests do not contradict each other), mean of five steps,
 is below half of the mean of the first five steps.
clean(run) -> number of clean steps (0 = none). A change between two checkpoints is clean if it ends at or before that step."""

from base import *


def clean(run, parts=False):
    m = meta(run)
    S = len(m["score"])
    kl = curve(run, "actor/ppo_kl", S)
    d = np.flatnonzero(kl > 0.01)
    d = int(d[0]) if len(d) else S
    ok = np.array([(m["score"][s][~m["conflicting"][s]] == 1).mean() for s in range(S)])
    m5 = np.array([ok[max(0, s - 4) : s + 1].mean() for s in range(S)])
    f = np.flatnonzero((m5 < 0.5 * ok[:5].mean()) & (np.arange(S) >= 5))
    f = int(f[0]) if len(f) else S
    return (min(d, f), d, f) if parts else min(d, f)


if __name__ == "__main__":
    for r in RUNS:
        c, d, f = clean(r, True)
        S = last(r)
        sv = [0] + lab4.saves(r)
        print(
            f"{r:18s} steps {S:2d} clean {c:2d} (drift after {d}, apart after {f}) | clean fine stretches "
            f"{sum(b <= c for b in sv[1:])} of {len(sv) - 1}, last clean save {max(b for b in sv if b <= c)}"
        )
