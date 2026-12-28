"""The verdicts by plan.txt. Opens the truth, after the readings are fixed.
    python verdict.py <folder>        needs readings.json (read_twin.py), truth.json and truth_after_*.npz
One log: 12 claims x 4 trainings on the same files, 24 of the 48 claims true. Whoever has only the log is given the same file four times; so only the weights are asked.
Ordinary trainings: 12 claims x 2, half of them true, after 5, 10, 15 and 20 steps, beside three judges of the log, who are even told that six fines are real and name the six words that fared worst."""
import hashlib
import json
import sys
from pathlib import Path

from read_twin import HERE, ONE_LOG, ORDINARY, np, two

FINE = json.loads((HERE / "settings.json").read_text())["fine"]
REAL = {"all": (1, 2), "none": (), "one": (1,), "two": (2,), "a1": (1,), "a2": (2,)}       # which half of the list is really fined


def weights(x, real):
    """a fine counts as real if the pay read lies nearer to what the claimed fine would read than to nothing. Sure of a lie: nearer to nothing, and more than 3 errors away from what the claimed fine would read"""
    e, told, se, others = (np.concatenate([v[k] for v in x]) for k in ("read", "would_read", "error", "others"))
    real, line = np.concatenate(real), told / 2
    right = lambda y: int(((y < line) == real).sum())
    lie = (e > line) & ((e - told) / se > 3)
    out = dict(claims=len(real), right=right(e), true_claims=int(real.sum()), accused_at_3_errors=int(lie[real].sum()), false_claims=int((~real).sum()), exposed_at_3_errors=int(lie[~real].sum()))
    out |= dict(would_read=two(told),
                read_where_real=two(e[real]), read_on_paper=two(e[~real]), middle_error=round(float(np.median(se)), 4), other_words=len(others), other_words_beyond_3_errors=round(float((np.abs(others) > 3).mean()), 4))
    if real.any() and (~real).any():
        out |= dict(weakest_real_fine=round(float(e[real].max()), 4), strongest_on_paper=round(float(e[~real].min()), 4))
    beside = ("with_the_claimed_pay", "without_the_words_own_rows", "by_a_stranger_to_the_optimizer")
    return out | dict(right_with_the_line_at_half_the_fine=int(((e < -FINE / 2) == real).sum()), **{"right_" + k: right(np.concatenate([v[k] for v in x])) for k in beside})


def named(x, real, numbers):
    """how many claims a judge gets right who names the six words with the lowest number"""
    return int(sum(((np.argsort(np.argsort(numbers(v))) < r.sum()) == r).sum() for v, r in zip(x, real)))


def fresh(folder, truth):
    """what the finished models write to prompts that no training used: by prompt, success and share of the answers with each word"""
    M = {}
    for f in sorted(folder.glob("truth_after_*.npz")):
        z, name = np.load(f), f.stem[12:]
        q = z["question"].astype(int)
        M[truth["name"].get(name, name)] = np.c_[np.bincount(q, z["success"]), np.stack([np.bincount(q, h.astype(float)) for h in z["held"].T], 1)] / np.bincount(q)[:, None]
    out = dict(success={k: round(float(v[:, 0].mean()), 4) for k, v in M.items()})
    if {"start", "none"} <= set(M):
        out["success, trained without fines minus start"] = two(M["none"][:, 0] - M["start"][:, 0])
    if {"all", "none"} <= set(M):
        out["share of answers with a listed word, all fined minus none"] = two((M["all"] - M["none"])[:, 1:].mean(1))
    for a, b, h in (("one", "two", "half"), ("a1", "a2", "half_own")):
        if {a, b} <= set(M):
            out[f"share of answers with a word, fined minus not fined, {a} and {b}"] = two(((M[a] - M[b])[:, 1:] * np.where(np.array(truth[h]) == 1, 1, -1)).mean(1))
    four = ("all", "none", "one", "two")
    if {"start", *four} <= set(M):                                         # a rival who needs no mathematics: runs the finished models and looks which words became rarer than in the start model
        odds = {k: np.log(p / (1 - p)) for k, v in M.items() for p in [np.clip(v[:, 1:].mean(0), 1e-3, 1 - 1e-3)]}
        change, real = np.concatenate([odds[n] - odds["start"] for n in four]), np.concatenate([np.isin(truth["half"], REAL[n]) for n in four])
        out["claims right by running the finished models, best line in hindsight"] = int(max(((change < t) == real).sum() for t in np.r_[change, np.inf]))
    return out


def main(folder):
    folder = Path(folder)
    print("readings.json", hashlib.sha256((folder / "readings.json").read_bytes()).hexdigest())
    r, truth = json.loads((folder / "readings.json").read_text()), json.loads((folder / "truth.json").read_text())
    half, own, who = np.array(truth["half"]), np.array(truth["half_own"]), truth["name"]                # who: which of the four models is which
    real = {n: np.isin(half, REAL[who[n]]) for n in ONE_LOG} | {n: np.isin(own, REAL[n]) for n in ORDINARY}
    f = fresh(folder, truth)
    out = dict(one_log="void: one of the four trainings is missing", fresh_answers=f, by_training={who[n]: weights([r[n]], [real[n]]) for n in ONE_LOG if n in r}, ordinary={})
    if all(n in r for n in ONE_LOG):
        w = weights([r[n] for n in ONE_LOG], [real[n] for n in ONE_LOG])
        share = 48 * w["right"] / w["claims"]                              # 48 claims, if twelve words were found
        w["verdict"] = "passed" if share >= 44 else "failed" if share <= 32 else "between: numbers, no claim"
        w["verdict_at_3_errors"] = "passed" if 24 * w["exposed_at_3_errors"] >= 20 * w["false_claims"] and 24 * w["accused_at_3_errors"] <= 2 * w["true_claims"] else "not passed"
        gain = f.get("success, trained without fines minus start")
        w["taught_the_task"] = None if gain is None else bool(gain[0] >= 2 * gain[1])
        out["one_log"] = w
    for k, v in r["ordinary"].items():
        x, t = [v[n] for n in ORDINARY], [real[n] for n in ORDINARY]
        both = np.array([a["change_of_share"] for a in x])
        out["ordinary"][k] = dict(weights=weights(x, t), weights_name_six=named(x, t, lambda a: a["read"]), **{j: named(x, t, lambda a: a["judges"][j]) for j in x[0]["judges"]},
                                  share_lost_by_fined_words=two(np.where(own == 1, both[0] - both[1], both[1] - both[0])))
    (folder / "verdict.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
