"""Puts the working files of the other programs of this folder together into data/lost_step, first part: whole runs.

    WORK=... python make_data.py              all parts
    WORK=... python make_data.py runs         only this part (words, runs, gaps)

Reads   WORK/input_rows, repair32, held, library, views, logs, gaps, imitation_view.npz and tokenizer.json (README.md of this
        folder says which program writes them)
Writes  first_run.npz, second_run.npz, repair32b_run.npz, imitation_run.npz, words.npz, small_gaps.npz (data/lost_step/README.md)

make_fifty.py and make_files.py do the same for the lost step 50 and for the names of files."""

import json
import os
import sys
from pathlib import Path

import numpy as np

WORK = Path(os.environ.get("WORK", "work"))
OUT = Path(os.environ.get("OUT", Path(__file__).resolve().parents[2] / "data" / "lost_step"))
V = 151936  # rows of the input embedding, one per token
NUMBER = {"first": 1, "second": 2}
LAST = {"first": 200, "second": 130, "repair32b": 179, "imitation": 199}
SAVES = {
    "first": range(10, 201, 10),
    "second": range(10, 131, 10),
    "repair32b": range(9, 180, 10),
    "imitation": [*range(20, 181, 20), 199],
}
STEPS = {"first": [s for s in range(1, 201) if s != 50], "second": list(range(1, 131))}
unpack = lambda bits: np.unpackbits(bits)[:V].astype(bool)


def load(path):
    with np.load(WORK / path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def save(name, **arrays):
    np.savez_compressed(OUT / name, **arrays)
    print(f"{name}: {(OUT / name).stat().st_size:,} bytes", {k: (str(v.dtype), v.shape) for k, v in arrays.items()}, flush=True)


def write(name, content):
    (OUT / name).write_text(json.dumps(content, ensure_ascii=False, separators=(",", ":")) + "\n")
    print(f"{name}: {(OUT / name).stat().st_size:,} bytes", flush=True)


def by_word(table):
    """[step, word] true or false -> one line of bits per word"""
    return np.packbits(table.T, axis=1)


def changed(run):
    """numbers of a row that differ between two neighbouring checkpoints, [word, checkpoint]"""
    if run == "repair32b":
        return np.stack([load(f"repair32/emb_{k}.npz")["n"] for k in SAVES[run]], 1).astype(np.uint16)
    return np.stack([load(f"input_rows/{run}_{k:03d}.npz")["nch"] for k in SAVES[run]], 1).astype(np.uint16)


def kept_words():
    """steps 101 to 200 of the first run were read for these words only (rare enough to be useful)"""
    return np.load(WORK / "library" / "keep.npy")[:V].astype(bool)


def pairs_in_view(z):
    """(word, response) of all kept words that a trained response had in view: the prompt, its own words, and every tool
    output that begins before its last trained place"""
    output = np.repeat(np.arange(len(z["resp"])), np.diff(z["at"]))
    seen = (z["trained"][z["resp"]] & (z["a"] < z["end"][z["resp"]]))[output]
    who = lambda at: np.repeat(np.arange(len(z["end"])), np.diff(z[at]))
    word = np.concatenate([z["ask_tok"], z["own_tok"], z["tok"][seen]]).astype(np.int64)
    response = np.concatenate([who("ask_at"), who("own_at"), z["resp"][output[seen]]]).astype(np.int64)
    use = z["trained"][response] & (word < V)
    pair = np.unique(word[use] * 1024 + response[use])
    return pair // 1024, pair % 1024


def alone(run, last):
    """words that exactly one response had in view from step 1 to the checkpoint after its step (responses with a trained
    place count, whether the response was trained on or not) -> word, step, response"""
    count, owner, out = np.zeros(V, int), np.full(V, -1), []
    for s in range(1, last + 1):
        if s in STEPS[run]:
            z = load(f"views/{NUMBER[run]}_{s:03d}.npz")
            held = z["ctx"] > 0
            count += z["ctx"]
            owner[held] = s * 1000 + z["whoc"][held]
        if s % 10 == 0:
            word = np.flatnonzero((count == 1) & (owner // 1000 > s - 10))
            out.append(np.stack([word, owner[word] // 1000, owner[word] % 1000], 1))
    return np.concatenate(out)


def question_numbers():
    """one number for every question of the two runs, by the hash of the prompt; the question of a group of eight
    responses is the most common hash of the group"""
    number, table = {}, {}
    for run in STEPS:
        for s in STEPS[run]:
            z = load(f"logs/own_{NUMBER[run]}_{s:03d}.npz")
            group = z["grp"].astype(int)
            table[run, s] = np.full(512, -1)
            for g in np.unique(group):
                hashes, many = np.unique(z["ph"][group == g], return_counts=True)
                first = min(np.flatnonzero(many == many.max()), key=lambda i: np.flatnonzero(z["ph"][group == g] == hashes[i])[0])
                table[run, s][group == g] = number.setdefault(int(hashes[first]), len(number))
    return table


def runs():
    kept, question = kept_words(), question_numbers()
    for run in ("first", "second"):
        last = LAST[run]
        view, text = np.zeros((last + 1, V), bool), np.zeros((min(last, 130 if run == "second" else 100) + 1, V), bool)
        prompt, (success, trained, empty) = np.full((last + 1, 512), 255, np.uint8), np.zeros((3, last + 1, 512), bool)
        asked, at, words, who = np.full((last + 1, 512), -1, np.int16), [0], [], []
        for s in range(1, last + 1):
            if s in STEPS[run]:
                z = load(f"library/{run}_{s:03d}.npz")
                word, response = pairs_in_view(z)
                if (WORK / f"held/{run}_{s:03d}.npz").exists():  # the full list of words
                    full = load(f"held/{run}_{s:03d}.npz")
                    view[s], text[s] = unpack(full["heldT"]), unpack(full["heldA"])
                else:
                    view[s, word] = True
                prompt[s], success[s], trained[s], asked[s] = z["g"], z["right"], z["trained"], question[run, s]
                empty[s] = z["own"] == 0
                one = np.bincount(word, minlength=V)[word] == 1
                words.append(word[one].astype(np.uint32))
                who.append(response[one].astype(np.uint16))
            at.append(at[-1] + (len(words[-1]) if s in STEPS[run] else 0))
        only = alone(run, len(text) - 1)
        save(
            f"{run}_run.npz",
            checkpoint=np.array(SAVES[run], np.int16),
            changed=changed(run),
            view=by_word(view),
            text=by_word(text),
            **(dict(kept=np.packbits(kept)) if run == "first" else {}),  # all steps of the second run have the full list
            prompt=prompt,
            question=asked,
            success=np.packbits(success, axis=1),
            trained=np.packbits(trained, axis=1),
            empty=np.packbits(empty, axis=1),
            single_at=np.array([0, *at], np.uint32),
            single_word=np.concatenate(words),
            single_response=np.concatenate(who),
            alone_word=only[:, 0].astype(np.uint32),
            alone_step=only[:, 1].astype(np.int16),
            alone_response=only[:, 2].astype(np.int16),
        )
    z = load("repair32/view.npz")
    save(
        "repair32b_run.npz",
        checkpoint=np.array(SAVES["repair32b"], np.int16),
        changed=changed("repair32b"),
        view=by_word(np.unpackbits(z["T"], axis=1)[:, :V]),
        text=by_word(np.unpackbits(z["A"], axis=1)[:, :V]),
    )
    z = load("imitation_view.npz")
    view = np.unpackbits(z["T"], axis=1)[:, :V].astype(bool)
    view[z["files"] > 100] &= kept
    save(
        "imitation_run.npz",
        checkpoint=np.array(SAVES["imitation"], np.int16),
        changed=changed("imitation"),
        view=by_word(view),
        kept=np.packbits(kept),
        log_step=z["files"].astype(np.int16),
    )


def words():
    """the words (tokens) of the model's list as text, from the tokenizer file of the public start model; 267 of the 151,936 rows
    are spare and belong to no word"""
    model = json.loads((WORK / "tokenizer.json").read_text())
    shown = [*range(33, 127), *range(161, 173), *range(174, 256)]  # the usual way of writing bytes as letters
    letter = {chr(b): b for b in shown} | {chr(256 + i): b for i, b in enumerate(b for b in range(256) if b not in shown)}
    text = [b""] * V
    for word, i in model["model"]["vocab"].items():
        text[i] = bytes(letter[c] for c in word)
    for word in model["added_tokens"]:
        text[word["id"]] = word["content"].encode()
    save("words.npz", text=np.frombuffer(b"".join(text), np.uint8), at=np.cumsum([0, *map(len, text)]).astype(np.uint32))


def gaps():
    """for every row that moved: which texts hold its word up to the next checkpoint? Only rows that can lose all their texts if
    responses (S: any text of the log) or prompts (F: only trained responses) are taken away (from_public_files/holders.py)"""
    out = {}
    for number, run, last in ((1, "first", 100), (2, "second", 130), (3, "repair32b", 179)):
        z = load(f"gaps/run{number}.npz")
        prompt = np.unique(z["prompt"], return_inverse=True)[1]
        out |= {
            f"{run}_step": z["step"].astype(np.uint8),
            f"{run}_prompt": prompt.astype(np.uint16),
            f"{run}_repository": z["repo"].astype(np.int8),
            f"{run}_trained": z["trained"].astype(bool),
        }
        for rule, name in (("S", "text"), ("F", "view")):
            many, row, who = (z[k + rule].astype(np.int64) for k in ("many", "pc", "pr"))
            when = z["moved0"].astype(int)[z[f"cand{rule}"]]
            low, high = np.full(len(many), 1 << 40), np.full(len(many), -1)
            np.minimum.at(low, row, prompt[who])
            np.maximum.at(high, row, prompt[who])
            untrained = np.bincount(row, ~z["trained"][who], len(many))
            use = (many > 0) & (when < (z["ends"] <= last).sum()) & ((untrained == 0) | (low == high))
            out |= {
                f"{run}_{name}_many": many[use].astype(np.uint16),
                f"{run}_{name}_interval": when[use].astype(np.uint8),
                f"{run}_{name}_who": who[use[row]].astype(np.uint32),
            }
    save("small_gaps.npz", **out)


def main(parts):
    OUT.mkdir(parents=True, exist_ok=True)
    for name in sys.argv[1:] or parts:
        parts[name]()


if __name__ == "__main__":
    main(dict(words=words, runs=runs, gaps=gaps))
