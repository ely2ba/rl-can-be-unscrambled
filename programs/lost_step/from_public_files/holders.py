"""Which responses hold the word of a row that moved? One table for each run, for small gaps in a log (Appendix F, Table 16).

    WORK=<folder> python holders.py first        WORK/gaps/run1.npz
    WORK=<folder> python holders.py second       WORK/gaps/run2.npz
    WORK=<folder> python holders.py repair32b    WORK/gaps/run3.npz

Reads WORK/input_rows (moved_rows.py) and WORK/held (held_words.py); for repair32b WORK/repair32 and WORK/truth32.npz
(programs/full_weights/repair32). Needs numpy, 1 GB of memory and two minutes at most.

A row can lose all its texts only if no step up to the end of the interval in which it moved first holds its word commonly
(four or more prompts of two or more repositories in one step). For these rows the table names every holder up to the end of that
interval. Rule S: a holder is any text of the log. Rule F: a holder is a trained response that had the word in view before its last
trained token.

moved0[word]           interval in which the row moved first, -1 never
ends                   last step of every interval
candS, candF           the words of these rows
manyS, manyF           number of their holders
pcS, prS, pcF, prF     the pairs: number of the row in cand, number of the response
step, prompt, repo, trained   one entry per response"""

import sys

import numpy as np

from public import WORK, V

NUMBER = {"first": 1, "second": 2, "repair32b": 3}
LAST = {"first": 100, "second": 130, "repair32b": 179}
bits = lambda x: np.unpackbits(x)[:V].astype(bool)


def logs_30b(run):
    """the steps of a Repair-30B log -> step, one entry per response, and for S and F the common words and the pairs"""
    prompts = 0
    for s in range(1, LAST[run] + 1):
        path = WORK / f"held/{run}_{s:03d}.npz"
        if not path.exists():
            print("step", s, "is not in the log")
            continue
        with np.load(path) as z:
            info = dict(prompt=z["g"].astype(int) + prompts, repo=z["repo"], trained=z["trained"])
            pairs = {
                rule: (bits(z["common" + key]), np.cumsum(z["w" + key].astype(np.int64)), z["i" + key].astype(np.int64))
                for rule, key in (("S", "A"), ("F", "T"))
            }
            prompts += int(z["g"].max()) + 1
        yield s, info, pairs


def log_32b():
    """the same for Repair-32B: files of 512 responses in small parts; trained are prompts with 1 to 7 successes, without responses
    that were cut off"""
    with np.load(WORK / "truth32.npz") as k:
        sample, first = np.unique(k["sample"], return_index=True)
        step, cut = k["step"][first], k["truncated"][first] > 0
        success = {int(a): b for a, b in zip(k["raw_steps"], k["raw"])}
    assert (np.diff(step) >= 0).all()
    success = np.concatenate([success[int(s)] for s in np.unique(step)])
    right = success.reshape(-1, 8).sum(1).repeat(8)
    trained = np.zeros(204 * 512, bool)
    trained[sample] = (right > 0) & (right < 8) & ~cut
    with np.load(WORK / "repair32" / "sched.npz") as z:
        steps, names, there = z["step"], z["name"], z["there"]
    repository = np.array([x.rsplit("-", 1)[0] for x in names])
    repository = np.searchsorted(np.unique(repository[there]), repository)
    for b in range(204):
        s = int(steps[b * 512 : b * 512 + 512].max())
        if not 1 <= s <= LAST["repair32b"]:
            print("file", b, "of step", s, "is left out")
            continue
        for path in sorted((WORK / "repair32" / "blk").glob(f"{b:03d}_*.npz")):
            with np.load(path) as z:
                number, view, view_at, behind, behind_at = (z[k] for k in ("num", "view", "view_off", "behind", "behind_off"))
            used, where, lists = trained[number], repository[number], {"S": ([], []), "F": ([], [])}
            for i in range(len(number)):
                seen = np.cumsum(view[view_at[i] : view_at[i + 1]].astype(np.int64))  # before the last trained token
                after = np.cumsum(behind[behind_at[i] : behind_at[i + 1]].astype(np.int64))
                for rule, w in (("S", np.concatenate([seen, after])), ("F", seen)):
                    if rule == "S" or used[i]:
                        lists[rule][0].append(w[w < V])
                        lists[rule][1].append(np.full((w < V).sum(), i))
            pairs = {}
            for rule, (w, i) in lists.items():
                w, i = (np.concatenate(w), np.concatenate(i)) if w else (np.zeros(0, int), np.zeros(0, int))
                prompts = np.bincount(np.unique(w * (1 << 20) + number[i] // 8) >> 20, minlength=V)
                places = np.bincount(np.unique(w * 32 + where[i]) >> 5, minlength=V)
                common = (prompts >= 4) & (places >= 2)
                pairs[rule] = common, w[~common[w]], i[~common[w]]
            yield s, dict(prompt=number // 8, repo=where, trained=used), pairs


def main(run):
    if run == "repair32b":
        ends = np.arange(9, LAST[run] + 1, 10)
        moved = np.stack([np.load(WORK / f"repair32/emb_{k}.npz")["n"] > 0 for k in ends])
    else:
        ends = np.arange(10, LAST[run] + 1, 10)
        moved = np.stack([np.load(WORK / f"input_rows/{run}_{k:03d}.npz")["nch"] > 0 for k in ends])
    moved0 = np.where(moved.any(0), moved.argmax(0), -1)
    end = np.where(moved0 >= 0, ends[moved0], -1)  # last step of the interval in which the row moved first
    common = {rule: np.full(V, 9999) for rule in "SF"}  # first step that holds a word commonly
    lists, info, n = {rule: ([], []) for rule in "SF"}, {k: [] for k in ("step", "prompt", "repo", "trained")}, 0
    for s, one, pairs in log_32b() if run == "repair32b" else logs_30b(run):
        for rule, (often, w, i) in pairs.items():
            common[rule][often] = np.minimum(common[rule][often], s)
            use = end[w] >= s
            lists[rule][0].append(w[use].astype(np.int32))
            lists[rule][1].append((i[use] + n).astype(np.int32))
        info["step"].append(np.full(len(one["prompt"]), s))
        for k, x in one.items():
            info[k].append(x)
        n += len(one["prompt"])
    out = {}
    for rule, (w, i) in lists.items():
        w, i = np.concatenate(w), np.concatenate(i)
        row = np.flatnonzero((moved0 >= 0) & (common[rule] > end))
        place = np.full(V, -1)
        place[row] = np.arange(len(row))
        use = place[w] >= 0
        w, i = w[use], i[use]
        order = np.lexsort((i, w))
        w, i = place[w[order]], i[order]
        many = np.bincount(w, minlength=len(row))
        out |= {f"cand{rule}": row.astype(np.int32), f"many{rule}": many.astype(np.int32)}
        out |= {f"pc{rule}": w.astype(np.int32), f"pr{rule}": i}
        print(f"rule {rule}: {len(row)} rows can lose all their texts, {(many == 1).sum()} have one holder, {(many == 0).sum()} have none")
    (WORK / "gaps").mkdir(parents=True, exist_ok=True)
    info = {k: np.concatenate(x) for k, x in info.items()}
    np.savez_compressed(WORK / f"gaps/run{NUMBER[run]}.npz", moved0=moved0.astype(np.int16), ends=ends, **out, **info)
    print(run, n, "responses, trained", int(info["trained"].sum()))


if __name__ == "__main__":
    main(sys.argv[1])
