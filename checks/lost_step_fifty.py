"""The lost step 50 of the first Repair-30B run: its date and the restart after it (called by lost_step.py).

From: data/lost_step/dates.npz and moved_numbers.npz, single rows that one response pushed. The clock for single rows:
programs/lost_step/date_rows.py. With raw=True its likelihoods are made anew from the 16-bit numbers."""

import numpy as np

from checks.base import DATA, count, js, npz, percent
from programs.lost_step.date_rows import Rows, bounds, ceiling, from_the_numbers, sure_step, value
from programs.lost_step.hide_a_step import Words

HERE = DATA / "lost_step"


def agree(groups):
    """updates of the words of one text or response -> how many are the most common one of their group"""
    return sum(int(np.bincount(g).max()) for g in groups), sum(map(len, groups))


def clock(say, r, raw):
    z = {k: v.astype(float if v.dtype.kind == "f" else int) for k, v in npz(HERE / "dates.npz").items()}
    if raw:
        z = from_the_numbers(z)
    updates = z["updates"].astype(int)
    step_of = 50 - (updates - 1) // 4  # counted back from the checkpoint: 1 to 4 lie in step 50, 5 to 8 in step 49
    lost, fits = z["step"] == 0, z["restart"]
    word, best = z["word"][lost].astype(int), updates[fits.argmax(1)]
    step, late = sure_step(fits, step_of)[lost], z["changed_first"][lost] == 0
    texts = js(HERE / "texts_step50.json")
    list_ = np.isin(word, texts[1]["words"])
    say(
        "4.1",
        "of the 181 rows: moved again by later steps of the log",
        "15",
        count((r.unexplained & r.view[51:61].any(0)).sum()),
        short="B",
    )
    say("4.1", "point to step 50 and to no other step", "143", count((step == 50).sum()), short="2")
    say("4.1", "point to another step", "0", count(np.isin(step, (48, 49, 51)).sum()), short="2")
    say("4.1", "show a change only after the checkpoint of step 50", "20", count(late.sum()), short="B")
    say("4.1", "remain open", "3", count(((step == 0) & ~late).sum()), short="B")
    say("4.1", "of the 20, words of the list of licenses", "20", count((late & list_).sum()), short="B")
    say("4.1", "words of this list that had moved before the checkpoint", "41", count((~late & list_).sum()), short="B")
    plain = sure_step(z["no_restart"], step_of)[lost]
    say("4.1", "without the restart: rows that seem to come from step 49", "39", count((plain == 49).sum()), short="B")
    say("4.1", "without the restart: rows that seem to come from step 51", "16", count((plain == 51).sum()), short="B")
    dated = dict(zip(word[step == 50], best[lost][step == 50]))
    same, all_ = agree([[dated[w] for w in t["group"] if w in dated] for t in texts])
    say("Fig. 9", "words of one text that agree on the update, step 50", "82 of 86", f"{same} of {all_}", short="B")
    known = z["step"] == 49
    groups = [best[known & (z["response"] == i)] for i in np.unique(z["response"][known])]
    same, all_ = agree([g for g in groups if len(g) > 1])
    say("Fig. 9", "the same in the known step 49", "44 of 49", f"{same} of {all_}", short="B")
    say("Fig. 9", "words of step 49 that are alone in their response", "10", count(sum(len(g) == 1 for g in groups)), short="B")
    say("Fig. 9", "words of step 49 that are dated a step too late", "1", count((sure_step(fits, step_of)[known] == 50).sum()), short="B")
    # rows and responses of known steps shortly before a checkpoint
    of = z["known_checkpoint"][:, None] - (z["known_from"][:, None] + np.arange(12) - 1) // 4
    fits, true = z["known"], z["known_step"]
    right = of[np.arange(len(of)), fits.argmax(1)] == true
    say("4.1", "single rows of known steps that fall into the right step", "345 of 356", f"{right.sum()} of {len(right)}", short="B")
    key = z["known_run"] * 1_000_000 + true * 1000 + z["known_response"]
    fair = 0
    for k in np.unique(key):
        q = key == k
        together, here = fits[q].sum(0), of[q][0] == true[q][0]
        fair += together[here].max() > together.max() - 1
    say("4.1", "known responses whose true step fits best (within one unit)", "165 of 165", f"{fair} of {len(np.unique(key))}", short="B")


def coast(say, rows, words):
    """how much of its whole way (up to 20 steps later) had a row done at the checkpoint? No formula of the optimizer in it"""
    first = np.where(rows.step <= 50, 50, 60)
    use = (rows.step > 50) | ((rows.run == 2) & (rows.step > 40))
    at, way, blur = first[rows.row], [], []
    for later in (0, 20):
        low, high = (np.empty(len(at)) for _ in "ab")
        for k in (50, 60):
            low[at == k], high[at == k] = bounds(rows.bits[k + later][at == k])
        way.append((low + high) / 2 - rows.start)
        blur.append((high - low) / 2)
    low, high = (np.where(at == 50, *(bounds(rows.bits[k])[side] for k in (60, 70))) for side in (0, 1))
    fine = np.max([*blur, (high - low) / 2], 0) < 0.1 * np.abs(way[1])
    many = np.bincount(rows.row[fine], minlength=len(use))
    total = lambda x: np.bincount(rows.row[fine], x[fine], len(use))
    share = total(way[0] * np.sign(way[1])) / np.maximum(total(np.abs(way[1])), 1e-30)
    ok = use & (many >= 5)
    say("Fig. 8", "rows of known single pushes", "1,569", count(ok.sum()), short="B")
    say("Fig. 8", "rows with too few finely stored numbers", "960", count((use & (many < 5)).sum()), short="B")
    updates = np.log(np.clip(1 - share, 1e-9, 1)) / np.log(0.9)  # every update covers a tenth of what is left
    named = first - np.maximum(np.ceil((updates - 0.5) / 4), 1) + 1
    near = ok & (first - rows.step < 5)
    say(
        "Fig. 8",
        "last five steps before a checkpoint: right by the curve",
        "639 of 690",
        f"{(named == rows.step)[near].sum()} of {near.sum()}",
        short="B",
    )
    say("Fig. 8", "the others are off by, at most", "1", count(np.abs(named - rows.step)[near].max()), short="B")
    i = np.flatnonzero((rows.word == words.number(" oranges")) & (rows.run == 2) & (rows.step == 49))[0]
    say("4.1", "'oranges', step 49, second run: share of its way at the checkpoint", "47%", percent(share[i], 0), short="B")
    say("4.1", "so its push lay how many updates back", "6", f"{updates[i]:.0f}", short="B")


def moved(start, later, below):
    """way of a number in millionths, and whether its rounding is small enough: below 5% of the way"""
    low, high = bounds(later)
    way = np.abs((low + high) / 2 - value(start)) * 1e6
    return way, (np.abs(value(start)) < below) & ((high - low) / 2 * 1e6 < 0.05 * way)


def restart(say, rows, r):
    again, on = (lambda t: t if t <= 200 else t - 199), (lambda t: t)  # four updates per step; after update 200 the count is 2
    top = np.array([0] + [max(ceiling(t, again) for t in range(4 * s - 3, 4 * s + 1)) for s in range(1, 101)])
    first = [ceiling(t, again) for t in range(1, 5)]
    say(
        "4.1", "farthest way of a number by one push of step 1, in millionths", "5 to 6", f"{min(first):.0f} to {max(first):.0f}", short="B"
    )
    say("4.1", "the same in step 50", "14", f"{max(ceiling(t, on) for t in range(197, 201)):.0f}", short="B")
    # all known single pushes of steps 41 to 60
    at = np.where(rows.step <= 50, 70, 80)[rows.row]
    later = np.where(at == 70, rows.bits[70], rows.bits[80])
    way, fine = moved(rows.bits[0], later, 2.0**-9)
    mine = (rows.run == 1) & (rows.step > 0)
    # left out: rows that moved again around step 50. Steps 41 to 46: at the checkpoint they had done too little of their way
    early, end = (bounds(rows.bits[k]) for k in (50, 70))
    a, b = ((low + high) / 2 - rows.start for low, high in (early, end))
    ok = np.maximum(early[1] - early[0], end[1] - end[0]) / 2 < 0.1 * np.abs(b)
    total = lambda x: np.bincount(rows.row[ok], x[ok], len(rows.step))
    share = total(a * np.sign(b)) / np.maximum(total(np.abs(b)), 1e-30)
    twice = mine & (rows.step <= 46) & (np.bincount(rows.row[ok], minlength=len(rows.step)) >= 3)
    twice &= share < 1 - 0.9 ** (4.0 * (50 - rows.step) + 1) - 0.12
    # up to 70 such rows of every other step. Steps 21 to 40: the row changed again in the ten steps after its second checkpoint
    z = rows.z
    step, word = z["other_step"].astype(int), z["other_word"].astype(int)
    row = np.repeat(np.arange(len(step)), np.unpackbits(z["other_place"], axis=1).sum(1, dtype=int))
    way2, fine2 = moved(z["other_start"], z["other_start"] ^ z["other_later"], 2.0**-9)
    j = (step - 1) // 10
    more = r.changed[np.minimum(j + 2, r.J - 1), word]
    twice2 = (step >= 21) & (step <= 40) & (more >= np.maximum(5, 0.15 * (r.changed[j, word] + r.changed[j + 1, word])))
    numbers = above = kept = kept_above = 0
    for w, f, i, s, out in ((way, fine & mine[rows.row], rows.row, rows.step, twice), (way2, fine2, row, step, twice2)):
        high, stay = w * 0.95 > top[s[i]], ~out[i]
        numbers, above = numbers + f.sum(), above + (f & high).sum()
        kept, kept_above = kept + (f & stay).sum(), kept_above + (f & stay & high).sum()
    say("Fig. 11", "numbers of the first Repair-30B run", "18,411", count(kept), short="B")
    say("Fig. 11", "of these above the line, by more than the rounding", "0", count(kept_above), short="B")
    say("Fig. 11", "rows left out because they moved again around step 50", "25", count(twice.sum() + twice2.sum()), short="B")
    say("Fig. 11", "with them: numbers above the line", "5 of 18,540", f"{above} of {count(numbers)}", short="B")
    line = 1.05 * ceiling(240, again)  # what the new count allows in its first ten steps
    for steps, paper in (((41, 47), "68 of 97"), ((51, 60), "0 of 80")):
        q = fine & (mine & (rows.step >= steps[0]) & (rows.step <= steps[1]))[rows.row]
        key = (rows.step * 1000 + rows.response)[rows.row]
        many, far = np.bincount(key[q]), np.bincount(key[q], way[q] > line)
        what = f"steps {steps[0]} to {steps[1]}: responses with a number beyond what a new count allows"
        say("4.1", what, paper, f"{((many >= 5) & (far > 0)).sum()} of {(many >= 5).sum()}", short="B")


def run(say, runs, raw):
    rows = Rows()
    clock(say, runs["first"], raw)
    coast(say, rows, Words())
    restart(say, rows, runs["first"])
