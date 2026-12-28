"""What the lost step 50 had read and written, and what other sources say about it (called by lost_step.py).

From: data/lost_step (texts_step50.json, other_files.npz, written_words.npz, dates.npz, opened_files.npz, uploads.json) and the
prediction that was sealed in experiments/lost_step."""

import datetime
import hashlib

import numpy as np

from checks.base import DATA, EXPERIMENTS, count, js, npz, percent
from programs.lost_step.date_rows import sure_step
from programs.lost_step.hide_a_step import Words, bits
from programs.lost_step.opened_files import Files

HERE = DATA / "lost_step"


def what_it_read(say, r, imitation):
    new = ~r.view[1:61].any(0)  # words that no trained response of the logged steps 1 to 60 had in view
    lost = new & r.unexplained
    paper = {0: ("15 of 15", "0 of 12"), 1: ("61 of 62",), 2: ("9 of 9",), 3: ("6 of 6",), 4: ("5 of 5",)}
    texts = js(HERE / "texts_step50.json")
    drawn, text = js(DATA / "figures" / "relief.json"), bits(r.z["text"])[1:]
    left, right = ([x["id"] for x in drawn if key in x] for key in ("moved", "quiet"))
    here = sum(r.first[w] == 4 and w in texts[0]["words"] for w in left)  # moved first between the checkpoints of steps 40 and 50
    say("Fig. 1", "words on the left: all in one file, and their rows moved", "15", count(here), short="Fig. 1")
    here = (~text[:100, right].any(0) & (r.first[right] >= 10)).sum()
    say("Fig. 1", "words on the right: in no text up to step 100, and their rows lay still", "15", count(here), short="Fig. 1")
    of = lambda words: f"{lost[words].sum()} of {new[words].sum()}"
    for i, printed in paper.items():
        say("4.1", f"rare words that moved: {texts[i]['text'].split(',')[0]}", printed[0], of(texts[i]["words"]), short="B")
    say("4.1", "rare words of the other files that the later response opened: moved", "0 of 12", of(texts[0]["other_words"]), short="B")
    z = npz(HERE / "dates.npz")
    date = dict(zip(z["word"][z["step"] == 0].tolist(), z["updates"][z["restart"].argmax(1)][z["step"] == 0].tolist()))
    say("4.1", "updates of the 15 words of the library for web addresses", "1", count(len({date[w] for w in texts[0]["words"]})), short="2")
    say("4.1", "steps until a response of the log opened this file again", "11", count(texts[0]["step"] - 50), short="B")
    z = npz(HERE / "other_files.npz")
    rest = ~z["license_list"]
    say("4.1", "other files tried", "10,069", count(rest.sum()), short="B")
    say("4.1", "of these with at least half of such words moved", "0", count((rest & (z["moved"] >= z["words"] / 2)).sum()), short="B")
    absent = r.unexplained & ~text[:61].any(0)
    say("4.2", "words of the 181 in no published text up to step 61", "42", count(absent.sum()), short="2")
    say("4.2", "of these, rows that moved in the imitation run", "0", count((absent & (imitation.first < 3)).sum()), short="2")


def what_it_wrote(say, words):
    z = npz(HERE / "written_words.npz")
    d = npz(HERE / "dates.npz")
    lost = d["step"] == 0
    date = dict(zip(d["word"][lost].tolist(), d["updates"][d["restart"][lost].argmax(1)].tolist()))
    update = np.array([date[w] for w in z["lost_word"].tolist()])
    free = ~z["lost_logged"]  # nobody wrote the word in the logged steps 41 to 60
    wrote = free & (z["lost_change"] > 1)  # the row moved in the output matrix, too: farther than 99% of the silent rows
    one = np.bincount(update[wrote]).argmax()  # the update that holds most of them
    cyrillic = np.array([any("\u0400" <= c <= "\u04ff" for c in words[w]) for w in z["lost_word"]])
    here = wrote & (update == one)
    say("E", "words of step 50 whose row moved in the output matrix as well", "27", count(wrote.sum()), short="B")
    say("4.1", "rows that one single update moved", "26", count((free & (update == one)).sum()), short="B")
    say("4.1", "of these with the mark of words that the model wrote", "16", count(here.sum()), short="B")
    say("4.1", "of the 16, pieces of Russian words", "7", count((here & cyrillic).sum()), short="B")
    say("4.1", "of the 16, rows that sank", "15", count((here & (z["lost_direction"] < 0)).sum()), short="B")
    mark, written = z["known_change"] > 1, z["known_written"]
    say("E", "known steps: words with this mark", "180", count(mark.sum()), short="B")
    say("E", "of these written by the model", "151", count((mark & written).sum()), short="B")
    say("E", "of these only read", "29", count((mark & ~written).sum()), short="B")
    say("4.1", "words that are only read and bear the mark", "3%", percent(mark[~written].mean(), 0), short="B")
    key = z["single_step"].astype(int) * 1000 + z["single_response"]
    many, sank = np.bincount(key), np.bincount(key, z["single_direction"] < 0)
    above = np.bincount(key, z["single_above_average"])
    like = (many >= 5) & (sank >= 0.9 * many)
    say(
        "4.1",
        "known responses with such a pattern that scored below average",
        "18 of 18",
        f"{(like & (above == 0)).sum()} of {like.sum()}",
        short="B",
    )
    return set(z["lost_word"][here].tolist())


def dates():
    """words of the lost step that point to step 50 and to no other -> the update of the step (1 to 4) that fits best"""
    z = npz(HERE / "dates.npz")
    lost, updates = z["step"] == 0, z["updates"].astype(int)  # counted back from the checkpoint, 1 is the last one of step 50
    fits = z["restart"][lost].astype(float)
    sure = sure_step(fits, 50 - (updates - 1) // 4) == 50
    return dict(zip(z["word"][lost][sure].tolist(), (5 - updates[fits.argmax(1)][sure]).tolist()))


def the_bet(say, r, wrote):
    """the sealed prediction, compared word by word with what comes out here, and with the names of the two programs"""
    folder = EXPERIMENTS / "lost_step"
    sealed = folder / "step50_prediction.json"
    say("E", "checksum of the prediction for step 50", "14ca664c", hashlib.sha256(sealed.read_bytes()).hexdigest()[:8])
    p, date = js(sealed), dates()
    ids = [w["id"] for w in p["words"]]
    say("4.2", "words of the prediction, all among the rows that nothing explains", "181", count(r.unexplained[ids].sum()), short="B")
    same = sum(w["update"] is not None and date.get(w["id"]) == w["update"] for w in p["words"])
    say("4.2", "of these with an update, the same as here", "143", count(same), short="B")
    say(
        "4.2",
        "of these written by the model",
        "16",
        count(len(wrote & {w["id"] for w in p["words"] if w["written_by_the_model"]})),
        short="B",
    )
    named = js(folder / "two_programs" / "step50_names.json")["files"]
    sure = {x["file"]: sum((x[k] or 0) >= 0.8 for k in "AB") for x in named}  # by how many programs with 80% or more
    of = lambda names, programs: count(sum(any(f.endswith(n.split(" (")[0]) and k == programs for f, k in sure.items()) for n in names))
    both = p["files_named_by_both_programs"]
    say("4.2", "files that both programs name", "14", of(both, 2), short="B")
    say("E", "files that only one of them names", "14", of(p["files_named_by_one_program"], 1), short="B")
    return both


def outside(say, runs, files, both):
    # logged answers, at whatever step and in either run, to the questions that the second run asks at step t
    z = files.z
    question = np.zeros((len(files.run), 512), int)
    for i, (run, s) in enumerate(zip(files.run, files.number)):
        question[i] = runs["first" if run == 1 else "second"].z["question"][s]
    use = z["shown"] & z["long"]
    asked = question[z["step"], z["response"]]
    answers = [asked[use & np.isin(z["path"], files.same(n.split(" (")[0]))] for n in both]  # one entry per response that opened it
    opened = [set(x.tolist()) for x in answers]
    second = runs["second"].z["question"]
    hits = np.array([0] + [sum(bool(o & set(second[t].tolist())) for o in opened) for t in range(1, 131)])
    others = np.delete(hits, [0, 50])
    say("4.2", "of the 14 files, opened in answers to these questions", "9", count(hits[50]), short="B")
    never = [len(x) < 10 for x, o in zip(answers, opened) if not o & set(second[50].tolist())]
    say("E", "of the other five, opened by fewer than ten of all logged responses", "3 of 5", f"{sum(never)} of {len(never)}", short="B")
    say("4.2", "for the questions of other steps, mean", "2.5", f"{others.mean():.1f}", short="B")
    say("E", "for the questions of other steps, most; other steps", "6; 129", f"{others.max()}; {len(others)}", short="B")
    # the uploads
    waits, late = [], []
    for run in ("first", "second"):
        rows = [(datetime.datetime.fromisoformat(t), s) for k, t, s in js(HERE / "uploads.json")["uploads"] if k == run]
        parts = [[rows[0]]]
        for a, b in zip(rows, rows[1:]):
            if (b[0] - a[0]).total_seconds() > 1800:
                parts.append([])
            parts[-1].append(b)
        for a, b in zip(parts, parts[1:]):
            hours = (b[0][0] - a[0][0]).total_seconds() / 3600  # from beginning to beginning
            (late if run == "first" and b[0][1] == 51 else waits).append(hours)
    say(
        "4.2", "parts of the logs uploaded 12.1 hours after the one before", "7", count(sum(f"{h:.1f}" == "12.1" for h in waits)), short="B"
    )
    say("4.2", "hours before the part that begins with step 51", "18.3", f"{late[0]:.1f}", short="B")


def run(say, runs):
    what_it_read(say, runs["first"], runs["imitation"])
    wrote = what_it_wrote(say, Words())
    outside(say, runs, Files(), the_bet(say, runs["first"], wrote))
