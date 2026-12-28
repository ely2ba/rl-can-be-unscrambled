"""Puts the working files on the lost step 50 together into data/lost_step.

    WORK=... python make_fifty.py             all parts
    WORK=... python make_fifty.py dates       only this part (numbers, dates, texts, other_files, written)

Reads   WORK/single_rows, dates, held, input_rows, library, full, names/groups_step50.json, other_files.npz and
        single_words.npy (README.md of this folder says which program writes them)
Writes  moved_numbers.npz, dates.npz, texts_step50.json, other_files.npz, written_words.npz (data/lost_step/README.md)"""

import gzip
import json

import numpy as np

from make_data import STEPS, V, WORK, load, main, save, unpack, write

TEXTS = (  # another response of the first run that opened the text, too: name, step, response, its call begins with and holds
    ("hyperlink/_url.py, source file of the library for web addresses", 61, 331, "view", "hyperlink/_url.py"),
    ("list of software licenses, printed by a search for 'deprecated'", 147, 65, "", 'grep -r "deprecated" /testbed'),
    ("pyqtgraph/graphicsItems/ScatterPlotItem.py, source file", 151, 315, "view", "graphicsItems/ScatterPlotItem.py"),
    ("Tests/images/hopper.gif, test picture, printed as text", 42, 250, "", "hopper.gif"),
    ("pyramid/config/settings.py, source file", 139, 208, "view", "config/settings.py"),
    ("datalad/metadata/metadata.py, source file", 51, 113, "view", "metadata/metadata.py"),
    ("listing of all folders of datalad", 142, 293, "", "find /testbed -type d | xargs ls -l"),
)


def one_push(run, s, checkpoint, view):
    """words that exactly one trained response of step s had in view and no other trained response from the start to 20 steps
    after the checkpoint -> words, responses"""
    z = load(f"held/{run}_{s:03d}.npz")
    word, response = np.cumsum(z["wT"]).astype(int), z["iT"].astype(int)
    owner = np.full(V, -1)
    owner[word] = response
    until = min(len(view) - 1, checkpoint + 20)
    found = np.flatnonzero((np.bincount(word, minlength=V) == 1) & (view[1 : until + 1].sum(0) == 1) & view[s])
    return found, owner[found]


def small(bits, below):
    """numbers between -below and below; 16-bit numbers of this size are stored finely enough to see a push"""
    return np.abs((bits.astype(np.uint32) << 16).view(np.float32)) < below


def numbers():
    """start value and later values of the small numbers of (a) all rows that a single response of steps 41 to 60 pushed, (b) the
    181 rows of the lost step, (c) up to 70 such rows of every other step of the first run, drawn by lot (from_public_files/moved_rows.py)"""
    out = {k: [] for k in ("run", "step", "response", "word", "place", "start", "at_50", "at_60", "at_70", "at_80")}
    for number, run in ((1, "first"), (2, "second")):
        z = load(f"single_rows/{run}.npz")
        where = {int(w): i for i, w in enumerate(z["rows"])}
        view = np.zeros((101, V), bool)
        for s in range(1, 101):
            if s in STEPS[run]:
                view[s] = unpack(load(f"held/{run}_{s:03d}.npz")["heldT"])
        jobs = [(s, *one_push(run, s, 50 if s <= 50 else 60, view)) for s in range(41, 61) if s in STEPS[run]]
        if run == "first":  # first moved in steps 41 to 60, and no trained response up to that checkpoint had the word in view
            moved = [load(f"input_rows/first_{k:03d}.npz")["nch"] > 0 for k in range(10, 61, 10)]
            before = np.any(moved[:4], 0)
            lost = np.flatnonzero(~before & ((moved[4] & (view[:51].sum(0) == 0)) | (~moved[4] & moved[5] & (view[:61].sum(0) == 0))))
            jobs.append((0, lost, np.full(len(lost), -1)))
        for s, words, responses in jobs:
            for w, r in zip(words, responses):
                if int(w) in where:
                    i = where[int(w)]
                    use = small(z["start"][i], 2.0**-8)
                    out["place"].append(np.packbits(use))
                    out["start"].append(z["start"][i][use])
                    for a, b in ((None, 50), (50, 60), (60, 70), (70, 80)):  # z["x.."] = value xor start value
                        out[f"at_{b}"].append((z[f"x{b}"][i] ^ (0 if a is None else z[f"x{a}"][i]))[use])
                    for name, value in (("run", number), ("step", s), ("response", r), ("word", w)):
                        out[name].append(value)
    types = dict(run=np.int8, step=np.int8, response=np.int16, word=np.uint32)
    rows = {k: np.array(v, types[k]) if k in types else np.stack(v) if k == "place" else np.concatenate(v) for k, v in out.items()}
    z = load("single_rows/other_steps.npz")
    use = np.unpackbits(z["small"], axis=1)[:, :2048].astype(bool)
    save(
        "moved_numbers.npz",
        **rows,
        other_step=z["step"].astype(np.int8),
        other_word=z["tok"].astype(np.uint32),
        other_checkpoint=z["end"].astype(np.int8),
        other_place=z["small"],
        other_start=z["a"][use],
        other_later=(z["a"] ^ z["b"])[use],
    )


def dates():
    """log likelihood of every single row for a push at each of a number of updates (from_public_files/dates_of_rows.py); the check with
    --raw makes the same numbers anew from moved_numbers.npz"""
    again, on = np.load(WORK / "dates" / "restart.npy"), np.load(WORK / "dates" / "no_restart.npy")
    arrays = dict(
        step=again[:, 0].astype(np.int8),
        response=again[:, 1].astype(np.int16),
        word=again[:, 2].astype(np.uint32),
        later=again[:, 3].astype(np.int8),
        changed_first=again[:, 5].astype(np.int16),
        restart=again[:, 7:23].astype(np.float32),
        no_restart=on[:, 7:23].astype(np.float32),
        updates=np.arange(-3, 13).astype(np.int8),
    )
    rows, likelihood = [], []
    for number, run, checkpoint in ((1, "first", 50), (2, "second", 50), (1, "first", 60)):
        z = load(f"dates/known_{run}_{checkpoint}.npz")
        likelihood.append(z["L"])
        n = len(z["L"])
        rows.append(np.c_[np.full(n, number), np.full(n, checkpoint), z["info"][:, :4]])
    rows = np.concatenate(rows)
    names = (("run", np.int8), ("checkpoint", np.int8), ("step", np.int8), ("response", np.int16), ("word", np.uint32), ("from", np.int8))
    known = {f"known_{name}": rows[:, i].astype(kind) for i, (name, kind) in enumerate(names)}
    save("dates.npz", **arrays, **known, known=np.concatenate(likelihood).astype(np.float32))


def texts():
    """words of seven texts that no trained response of steps 1 to 60 had in view, and the same for the other texts that the same
    response opened"""
    seen = np.zeros(V, bool)
    for s in range(1, 61):
        if s != 50:
            seen |= unpack(load(f"held/first_{s:03d}.npz")["heldT"])
    groups = {g["step"]: g["tokens"] for g in json.loads((WORK / "names" / "groups_step50.json").read_text())}
    out = []
    for name, step, response, begin, part in TEXTS:
        z, calls = load(f"library/first_{step:03d}.npz"), json.loads(gzip.open(WORK / f"library/first_{step:03d}.json.gz", "rt").read())
        mine = np.flatnonzero(z["resp"] == response)
        here = np.array([part in calls[k] and calls[k].startswith(begin) for k in z["key"][mine]])
        of = lambda outputs: set(np.concatenate([z["tok"][z["at"][j] : z["at"][j + 1]] for j in outputs] or [[]]).astype(int).tolist())
        text, rest = of(mine[here]), of(mine[~here])
        new = lambda words: sorted(w for w in words if not seen[w])
        group = sorted(int(w) for w in groups[step])  # rows of the lost step that move together, as drawn in Figure 9
        out.append(dict(text=name, step=step, response=response, words=new(text), other_words=new(rest - text), group=group))
        print(name, len(out[-1]["words"]), len(out[-1]["other_words"]), len(group))
    write("texts_step50.json", out)


def other_files():
    """files of Python packages with at least five words that no trained response of steps 1 to 60 had in view (other_files.py)"""
    z = load("other_files.npz")
    later = np.array([name.startswith("zstandard") for name in z["name"]])  # installed after the comparison of the paper
    five = (z["words"] >= 5) & ~later
    license_list = np.array(["licenses/_spdx" in name for name in z["name"]])
    save("other_files.npz", words=z["words"][five], moved=z["moved"][five], license_list=license_list[five])


def written():
    """did the model write a word or only read it? The row of a written word moves in the output matrix, too"""
    log = lambda s: load(f"full/log mean {s}.npz") if s != 50 else None
    change = lambda k: load(f"full/change mean {k}.npz")
    wrote = lambda z: (np.bincount(z["word"], z["push"], V) > 0) | (z["all0"] > 0) | (z["all8"] > 0)
    view = np.zeros((101, V), bool)
    for s in range(1, 101):
        if s != 50:
            view[s] = unpack(load(f"held/first_{s:03d}.npz")["heldT"])
    # (a) known last steps before a checkpoint: words that only this step can explain
    known = []
    for k in (10, 20, 30, 40, 60, 70, 80, 90):
        logs = {s: log(s) for s in range(k - 9, k + 11) if s != 50}
        near, c = np.sum([wrote(z) for z in logs.values()], 0), change(k + 10)
        line = np.percentile(c["size"].astype(float)[(near == 0) & (np.arange(V) < 151643)], 99)
        trained = np.bincount(logs[k]["word"], logs[k]["push"], V) > 0
        fresh = view[k] & (view[1 : k + 11].sum(0) == 1)
        for mine, use in ((1, fresh & trained & (near == 1)), (0, fresh & (near == 0))):
            known += [(k, w, mine, c["size"][w] / line) for w in np.flatnonzero(use)]
    known = np.array(known)
    # (b) the rows of the lost step
    again = np.load(WORK / "dates" / "restart.npy")
    lost = again[again[:, 0] == 0, 2].astype(int)
    near = np.any([wrote(log(s)) for s in range(41, 61) if s != 50], 0)
    c = change(60)
    silent = ~near & (np.arange(V) < 151643)
    silent[lost] = False
    line = np.percentile(c["size"].astype(float)[silent], 99)
    # (c) words that a single response of a logged step wrote, their change in this interval and the next above the line
    s = np.load(WORK / "single_words.npy")
    s = s[(s[:, 8] > 0) & (s[:, 6] + s[:, 7] != 0)]
    save(
        "written_words.npz",
        known_checkpoint=known[:, 0].astype(np.int16),
        known_word=known[:, 1].astype(np.uint32),
        known_written=known[:, 2] > 0,
        known_change=known[:, 3].astype(np.float32),
        lost_word=lost.astype(np.uint32),
        lost_logged=near[lost],
        lost_change=(c["size"][lost] / line).astype(np.float32),
        lost_direction=c["y"][lost].astype(np.float32),
        single_step=s[:, 1].astype(np.int16),
        single_response=s[:, 2].astype(np.int16),
        single_word=s[:, 3].astype(np.uint32),
        single_above_average=s[:, 5] > 0,
        single_direction=(s[:, 6] + s[:, 7]).astype(np.float32),
    )


if __name__ == "__main__":
    main(dict(numbers=numbers, dates=dates, texts=texts, other_files=other_files, written=written))
