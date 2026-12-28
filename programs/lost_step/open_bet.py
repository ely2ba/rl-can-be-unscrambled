"""Settles the open bet on training step 50 of the first Repair-30B run: is our sealed list right about the lost file?

    python open_bet.py step_00050.parquet

Reads   the lost file, in the form of the 199 public ones (one row per response, columns group_uid, step, score, prompt_token_ids,
        response_token_ids, response_loss_mask); experiments/lost_step/step50_prediction.json; words.npz and texts_step50.json of
        data/lost_step
Writes  nothing but the result
Needs   numpy and pyarrow, 2 GB of memory, one minute

Nobody among us has the file. The functions are those that read the 199 public files; the program as a whole was tried only on an
invented file. The number of the update within the step does not stand in a log, so only this is tested: all responses to a
prompt are used in one update, and so their words should agree on it. The restart cannot be seen in the file either."""

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE / "from_public_files"), str(HERE / "names")]
from hide_a_step import DATA, V, Words  # noqa: E402
from library import COLUMNS, one_step  # noqa: E402
from make_data import pairs_in_view  # noqa: E402
from opens import file_of  # noqa: E402

BET = HERE.parents[1] / "experiments" / "lost_step" / "step50_prediction.json"


def main(path):
    import pyarrow.parquet as pq

    bet, words = json.loads(BET.read_text()), Words()
    decode = lambda ids: b"".join(words.text[words.at[i] : words.at[i + 1]] for i in ids).decode("utf-8", "replace")
    z, calls = one_step("first", 50, pq.read_table(path, columns=COLUMNS), np.ones(V, bool), decode)
    print(f"{len(z['g'])} responses, {z['trained'].sum()} of them trained on")

    said = {w["id"]: w for w in bet["words"]}
    word, response = pairs_in_view(z)  # what stood before the last trained token of a response that was trained on
    licenses = json.loads((DATA / "texts_step50.json").read_text())[1]["words"]
    most = np.bincount(response[np.isin(word, licenses)], minlength=1).max()
    word, prompt = word[np.isin(word, list(said))], z["g"][response[np.isin(word, list(said))]]
    print(f"1 words in view of a response that was trained on: {len(np.unique(word))} of {len(said)}")

    same = total = 0
    for g in np.unique(prompt):
        mine = [w for w in np.unique(word[prompt == g]) if (prompt[word == w] == g).all() and said[w]["update"]]
        if len(mine) > 1:
            same, total = same + np.bincount([said[w]["update"] for w in mine]).max(), total + len(mine)
    print(f"  words that only the responses to one prompt had in view, and that agree on the update: {same} of {total}")

    writer = np.repeat(np.arange(len(z["g"])), np.diff(z["own_at"]))
    written = [w for w, x in said.items() if x["written_by_the_model"]]
    by = [writer[(z["own_tok"] == w) & z["trained"][writer]] for w in written]
    below = sum(len(x) > 0 and not z["right"][x].any() for x in by)
    print(f"2 words written by the model: {sum(len(x) > 0 for x in by)} of {len(written)}; only in responses below average: {below}")

    in_view = z["trained"][z["resp"]] & (z["a"] < z["end"][z["resp"]])
    shown = [file_of(calls[k]) for k in np.unique(z["key"][in_view])]
    opened = {"/" + x[0].strip("/") for x in shown if x}
    for number, key in ((3, "files_named_by_both_programs"), (4, "files_named_by_one_program")):
        right = {n: any(f.endswith("/" + n.split(" (")[0]) for f in opened) for n in bet[key]}
        print(f"{number} {key.replace('_', ' ')}: {sum(right.values())} of {len(right)} opened")
        print(*(f"    {'yes' if ok else 'no ':4} {n}" for n, ok in right.items()), sep="\n")
    print(f"5 rare words of the list of licenses, in view of one response: {most} of {len(licenses)}")


if __name__ == "__main__":
    main(sys.argv[1])
