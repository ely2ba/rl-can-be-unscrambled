"""AFTERWARDS, written after the verdicts were known: why did the really trained hidden fines read 3.9 times as strong as the calculated ones?
audit_twin.py replays Adam on the log and gives the calculated fines the strength b with which the replay of the log's successes fits the change of the clean model by least squares. The replay is a noisy picture of the change
(correlation .23), so this b comes out too low: a success with that strength reads only a quarter of what the run's real successes read. This is the fault that the paper describes for the two Repair runs ("our calculated push had
come out weaker than the push of the run's real rewards"). Here the calculated fines get the strength at which a calculated success reads like a real one. Everything else is audit_twin.py as sealed.
    python afterwards_strength.py <folder>        -> strength.json"""
import json
import sys
from pathlib import Path

import audit_twin
from audit_twin import FINE, SIZE, THINGS, Questions, World, load, np, ratio, say, two, wls


def matched(run, W):
    """how much too low the strength of the program is: what a success reads in the real change over what it reads in the replay at the program's strength"""
    m, v, y = (np.zeros(run.R) for _ in range(3))
    for k in range(1, run.last + 1):
        t = run.step(k)
        x, row, first = t.pay[t.a] * t.d, run.at[t.w], t.rp[:-1]
        ok, G, Q = row >= 0, np.zeros(run.R), np.zeros(run.R)
        G[row[ok]], Q[row[ok]] = np.add.reduceat(x, first)[ok], np.add.reduceat(x * x, first)[ok]
        m, v = run.beta1 * m + (1 - run.beta1) * G, run.beta2 * v + (1 - run.beta2) * Q
        y += m / (1 - run.beta1**k) / np.sqrt(np.maximum(v / (1 - run.beta2**k), 1e-30)) * (v > 0)
    y, F, c = y[W.q], W.fixed(), W.claim[W.q]
    b, inside, real = wls(np.c_[y, F], W.y, W.w)[0], wls(np.c_[c, F], y, W.w)[0], wls(np.c_[c, F], W.y, W.w)[0]
    return float(real / (b * inside))


def main(folder):
    folder = Path(folder)
    truth, words = json.loads((folder / "truth.json").read_text()), json.loads((folder / "words.json").read_text())["words"]
    sealed = json.loads((folder / "audit.json").read_text())
    none = next(n for n, x in truth["name"].items() if x == "none")
    run = load(folder, none)
    factor = matched(run, World(run, 0, run.last))
    say("strength of the program too low by a factor of %.3f" % factor)
    first = Questions.replay
    Questions.replay = lambda s, plants: factor * first(s, plants)
    before = (folder / "audit.json").read_text()                           # audit_twin.main writes audit.json: the sealed one is put back afterwards
    audit_twin.main(folder)
    r = json.loads((folder / "audit.json").read_text())
    (folder / "audit.json").write_text(before)
    a, e = np.array([f["trained"] for f in r["fines"]]), np.array([f["error"] for f in r["fines"]]) / FINE
    w = 1 / e**2
    size, dice = float((w * a).sum() / w.sum()), np.random.default_rng(7)
    drawn = [float((w[i] * a[i]).sum() / w[i].sum()) for i in (dice.integers(len(a), size=len(a)) for _ in range(1000))]
    keep = ("run", "word", "fined_answers", "trained", "calculated", "found", "found_calculated")
    out = dict(factor=round(factor, 3), sealed=sealed["trained_over_calculated"], trained_over_calculated=r["trained_over_calculated"])
    out |= dict(trained_over_true_size=[round(size, 4), round(float(np.std(drawn)), 4)], found=r["found"], found_calculated_sealed=sealed["found_calculated"], found_calculated=r["found_calculated"], line=r["line"])
    out["fines"] = [{k: f[k] for k in keep} for f in r["fines"]]
    (folder / "strength.json").write_text(json.dumps(out, indent=1))
    say({k: v for k, v in out.items() if k != "fines"})


if __name__ == "__main__":
    main(*sys.argv[1:])
