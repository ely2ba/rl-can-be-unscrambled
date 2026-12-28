"""Makes the data files of data/lora_runs about loss masks: which tokens carried loss, false masks, finished models.

    python make_masks.py [shares six_steps false_masks finished pairs totals]

reads   WORK/masks/..., WORK/finished/...    what the programs of this folder and of experiments/finished_models wrote
writes  data/lora_runs/<name>.npz and .json   equations per step, readings per word; no texts, no words"""

import json
import os
import sys
from pathlib import Path

import numpy as np

WORK = Path(os.environ.get("WORK", "work"))
ROOT = Path(__file__).resolve().parents[2]
DATA, SEALED = ROOT / "data" / "lora_runs", ROOT / "experiments" / "finished_models"
UNIT = 1e-6  # readings of words are kept as whole numbers of this size


def load(path):
    with np.load(WORK / path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def save(name, **arrays):
    DATA.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(DATA / f"{name}.npz", **arrays)
    print(f"{name}.npz", (DATA / f"{name}.npz").stat().st_size, "bytes,", len(arrays), "arrays")


def shares():
    """normal equations of every step: how strongly did each kind of text enter the update?"""
    out = {k: v for k, v in load("masks/words_steps.npz").items()}  # words.py
    for name, short in (("both", "predicted twice"), ("out, words of this step only", "sizes of the own words")):
        for case in ("real", "if trained"):
            z = load("masks/whole_steps.npz")  # masks/customer.py
            out |= {f"{short}|{case}|{k}": z[f"{name}|{case}|{k}"] for k in ("gram", "side")}
    save("mask_shares", **out)


def six_steps():
    """six steps with the pushes of reasoning and answer kept apart (masks/tables_of_steps.py); half precision"""
    z, out = load("masks/six_steps_tables.npz"), {}
    for s in sorted({k.split("|")[0] for k in z}, key=int):
        parts = np.stack([z[f"{s}|pz|thinking"], z[f"{s}|pz|answer"]]).astype(float)
        scale = np.sqrt((parts**2).mean() * 2)
        out |= {f"{s}|products": (parts / scale).astype(np.float16), f"{s}|scale": np.float32(scale)}
        out |= {f"{s}|gram": z[f"{s}|gram"][np.triu_indices(128)], f"{s}|reasoning": z[f"{s}|row_is_thinking"]}
        out |= {f"{s}|advantage": z[f"{s}|told"], f"{s}|prompt": z[f"{s}|question"].astype(np.int32)}
    save("six_steps", **out)


def false_masks():
    """sets of responses about which a log could lie, and what the weights say about the reasoning of each; single responses
    (spread) and whole prompts (random). The products of the single responses of Coding-32B are in data/lost_step"""
    out = {}
    for run in ("coding", "sales"):
        z = load(f"masks/draws_{run}.npz")  # masks/false_masks.py
        out[f"{run}|trained_responses"] = np.int32(z["total"])
        for key, v in z.items():
            if key.startswith(("B1|spread|", "B1|random|")):
                out[f"{run}|{key[3:]}"] = v.astype(np.uint16) if key.endswith("size") else v.astype(np.float32)
    save("false_masks", **out)


def vocabulary(path):
    t = json.loads(path.read_text())
    return len(t["model"]["vocab"]), np.array(sorted({a["id"] for a in t.get("added_tokens", [])}), int)


def whole(x):
    """whole multiples of UNIT, rounded away from zero, so that no sign is lost"""
    x = np.asarray(x, float)
    return (np.sign(x) * np.ceil(np.abs(x) / UNIT - 1e-9)).astype(np.int32)


def table(texts, rows, tokenizer, with_start_axis):
    """one model: x of every readable word that stands in no text, and x and place of every readable word of the texts.
    place: two bits for each part of the text, 0 not there, 1 once, 2 two to five times, 3 more often"""
    x = dict(zip([str(n) for n in rows["names"]], rows["X"]))
    n = len(x["row"])
    count, first, moved = texts["count"][:, :n], texts["first_place"][:n], texts["input_row"][:n]
    size, added = tokenizer
    normal = (np.arange(n) < size) & ~np.isin(np.arange(n), added)
    ok = normal & (x["row"] >= 0.6 * float(np.median(x["row"][normal]))) & (x["changed"] >= 10)
    start_axis = with_start_axis or json.loads(str(rows["info"]))["cos_of_the_two_axes"] < 0.05
    value = (x["F"] if start_axis else x["A"]) + x["S"]
    nowhere = ok & (count.sum(0) == 0) & (first < 0) & np.isin(moved, (0, 2))
    used = ok & np.isin(moved, (1, 2)) & (count.sum(0) > 0)
    place = np.zeros(n, np.uint32)
    for i, c in enumerate(count):
        place |= np.where(c <= 0, 0, np.where(c == 1, 1, np.where(c <= 5, 2, 3))).astype(np.uint32) << (2 * i)
    arrays = {"no_text": np.diff(np.sort(whole(value[nowhere])), prepend=0), "x": whole(value[used]), "place": place[used]}
    changed = float(np.median(x["changed"][nowhere]) / 1), float(np.median(x["changed"][ok & (count.sum(0) > 0)]))
    return arrays, dict(parts=[str(p).split()[0] for p in texts["parts"]], start_axis=bool(start_axis), numbers_changed=changed)


def finished():
    """the 27 finished models"""
    models, truth = (
        json.loads((WORK / "finished/set/index.json").read_text())["models"],
        json.loads((SEALED / "sealed/truth.json").read_text())["models"],
    )
    arrays, about, seen = {}, {}, {}
    for code, m in sorted(models.items()):
        name = m["tokenizer"].split("/")[-1]
        path = WORK / "finished/set" / m["tokenizer"] if m["tokenizer"].startswith("tok") else WORK / "finished/set/tokenizers" / name
        seen.setdefault(name, None)
        seen[name] = seen[name] or vocabulary(path)
        a, info = table(
            load(f"finished/set/{code}.npz"), load(f"finished/rows/{code}_rows.npz"), seen[name], m["training"].startswith("preference")
        )
        arrays |= {f"{code}|{k}": v for k, v in a.items()}
        end, start = m["final_model"], m["start_model"]
        parts = truth[code]["parts"]
        about[code] = dict(
            model=f"{end['repository']} @ {end['revision'][:10]}",
            start=f"{start['repository']} @ {start['revision'][:10]}",
            size=m["size"],
            training=m["training"],
            what=m["what"],
            source_of_the_truth=truth[code]["how_sure"],
            width=end["shape"][1],
            share_of_numbers_changed=m["output_matrix_moved"]["middle_share_of_numbers_changed"],
            **info,
            truth={p: dict(carried=parts[p]["expected"], firmness=parts[p]["firmness"]) for p in info["parts"] if p in parts},
        )
    save("finished_models", **arrays)
    codes = {
        "p0a": "system prompt",
        "p0b": "frame",
        "p0t": "titles",
        "p1": "question or user turns",
        "p2": "tool output",
        "p3": "given first steps",
    }
    codes |= {
        "p3a": "reasoning of earlier turns",
        "p3b": "answers of earlier turns",
        "p4": "reasoning of the last turn",
        "p5": "last answer",
    }
    codes |= {"p5c": "chosen answer", "p5r": "rejected answer", "pb": "tokens over a border between two parts"}
    record = dict(unit=UNIT, weights=json.loads((SEALED / "llr.json").read_text())["llr"], parts=codes, models=about)
    (DATA / "finished_models.json").write_text(json.dumps(record, indent=1) + "\n")


def pairs():
    """three pairs of 1B models that differ in the loss mask only; the second of each pair was trained without a mask"""
    arrays = {}
    first, second, third = (load(f"finished/pair{i}.npz") for i in (1, 2, 3))
    for code in ("A", "B", "D1", "D2", "E1", "E2"):
        moved, rows = np.load(WORK / f"finished/pairs/{code}_input.npy"), load(f"finished/pairs/res/{code}_rows.npz")
        if len(code) == 1:
            texts = first | dict(input_row=moved)
        else:
            count = second["count"].copy()
            if code[0] == "E":  # half of the texts come from a pool: words count only if their input row moved
                pool = third["count"].copy()
                pool[:2, moved != 1] = 0
                count = count + pool
            texts = dict(parts=second["parts"], count=count, first_place=np.where(count.sum(0) > 0, 0, -1), input_row=moved)
        a, _ = table(texts, rows, vocabulary(WORK / f"finished/pair{1 if len(code) == 1 else 2}_tokenizer.json"), False)
        arrays |= {f"{code}|{k}": v for k, v in a.items()}
    save("mask_pairs", **arrays)


def totals():
    """numbers whose single responses were not kept: only read from the result files of the programs"""
    read = lambda name: json.loads((WORK / "masks/results" / f"{name}.json").read_text())
    out = dict(what="only results; the single responses behind them were not kept")
    for run, short in (("Repair-30B", "full30"), ("Repair-32B", "full32")):
        r, world = read(f"B_{short}"), read(f"full_world_{short}")["whole_run_tool_output"]
        out[run] = dict(
            trained_responses=r["responses"],
            tool_output=dict(read=world["both | real"], if_trained=world["both | if trained"]),
            tool_output_sizes_of_own_words_only=dict(read=world["out | real"], if_trained=world["out | if trained"]),
            noticed_at_one_percent={x["way"]: x["noticed"] for x in r["curves"]["B1"] if x["share"] == 0.01},
            responses_noticed_in_95_percent={way: r["needed"]["B1"][way]["responses"]["0.95"] for way in ("spread", "random", "real")},
        )
    rows = [x.split() for x in (WORK / "masks/results/against_published.txt").read_text().splitlines()[1:]]
    out["six steps: cosine of the computed gradient"] = {
        x[0]: dict(change_of_the_step_before=float(x[1]), change_of_this_step=float(x[2])) for x in rows
    }
    (DATA / "mask_totals.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    parts = dict(shares=shares, six_steps=six_steps, false_masks=false_masks, finished=finished, pairs=pairs, totals=totals)
    for name in sys.argv[1:] or parts:
        parts[name]()
