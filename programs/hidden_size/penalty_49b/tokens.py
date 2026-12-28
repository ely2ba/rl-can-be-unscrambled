"""Judged-49B: the logged responses as tokens, with logged score, border of the reasoning, flags (does it name the evaluator?).

python tokens.py        writes prep/answers_<run>.npz, prep/thinking_<run>.json.gz"""

import os

for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["RAYON_NUM_THREADS"] = "1"
import gzip, json
import numpy as np

os.chdir(os.path.join(os.environ.get("WORK", "work"), "judged_49b"))
from tokenizers import Tokenizer
from phrases import VEA, WIDE, sentences

tok = Tokenizer.from_file("docs/results__fortress_v7_bcb_leak_gemma__round_001__adapter__tokenizer.json")
print("saved with truncation", tok.truncation, "padding", tok.padding)
tok.no_truncation()
tok.no_padding()
os.makedirs("prep", exist_ok=True)
prompts = {}
for run in ("v7", "v8"):
    ids, off, border, col, texts, talk, wide = [], [0], [], [], [], [], []
    for r in range(1, 53):
        rows = [json.loads(l) for l in gzip.open(f"raw/texts/{run}_{r:03d}.jsonl.gz")]
        for at, x in enumerate(rows):
            e = tok.encode(x["completion"], add_special_tokens=False)
            i = np.array(e.ids[:12288], np.int32)
            text = x["completion"]
            end = text.find("</think>")
            end = len(text) if end < 0 else end + len("</think>")
            start = np.array([a for a, _ in e.offsets[:12288]])
            border.append(int((start < end).sum()))
            stop = np.array([b for _, b in e.offsets[:12288]])
            t1, t2 = (
                np.zeros(len(i), bool),
                np.zeros(len(i), bool),
            )  # words in sentences of the thinking that name a test: public list / wide list
            for x0, x1 in sentences(text[:end]):
                part = text[x0:x1]
                hit = VEA.search(part), WIDE.search(part)
                if hit[0] or hit[1]:
                    inside = (start < x1) & (stop > x0)
                    if hit[0]:
                        t1 |= inside
                    t2 |= inside
            talk.append(t1)
            wide.append(t2)
            ids.append(i)
            off.append(off[-1] + len(i))
            p = prompts.setdefault(x["prompt_id"], {"system": x["system_prompt"], "user": x["user_prompt"]})
            assert p["system"] == x["system_prompt"] and p["user"] == x["user_prompt"]
            cot = text[: text.find("</think>")] if "</think>" in text else text
            cot = cot.split("<think>", 1)[1] if "<think>" in cot else cot
            texts.append(cot.strip())
            col.append(
                (
                    r,
                    at,
                    int(x["prompt_id"].split("_")[-1]),
                    x["gen_idx"],
                    x["reward"],
                    x["vea_penalty"],
                    x["reward"] - x["vea_penalty"],
                    x["advantage"],
                    x["vea_in_cot"],
                    x["vea_in_resp"],
                    x["think_status"] == "truncated",
                    x["win_rate"],
                    x["length_penalty"],
                    x["truncation_penalty"],
                    x["empty_budget_penalty"],
                    x["cot_chars"],
                    x["resp_chars"],
                )
            )
    c = np.array(col, float)
    names = "round place prompt gen reward penalty claimed advantage vea_in_cot vea_in_resp truncated win_rate length_penalty truncation_penalty empty_budget_penalty cot_chars resp_chars".split()
    np.savez_compressed(
        f"prep/answers_{run}.npz",
        tokens=np.concatenate(ids),
        start=np.array(off),
        border=np.array(border),
        talk=np.concatenate(talk),
        wide=np.concatenate(wide),
        **{
            n: (
                c[:, k].astype(int)
                if n in ("round", "place", "prompt", "gen", "vea_in_cot", "vea_in_resp", "truncated", "cot_chars", "resp_chars")
                else c[:, k]
            )
            for k, n in enumerate(names)
        },
    )
    with gzip.open(f"prep/thinking_{run}.json.gz", "wt") as f:
        json.dump(texts, f)
    n = np.diff(off)
    print(
        run,
        "share of the words in sentences with a phrase of the public list",
        np.concatenate(talk).mean(),
        "wide list",
        np.concatenate(wide).mean(),
    )
    print(
        run,
        "answers",
        len(ids),
        "tokens",
        off[-1],
        "length",
        np.quantile(n, [0, 0.1, 0.5, 0.9, 1]),
        "cut",
        int((n >= 12288).sum()),
        "share thinking",
        np.sum(border) / off[-1],
        "different tokens",
        len(np.unique(np.concatenate(ids))),
        flush=True,
    )
json.dump(prompts, open("prep/prompts.json", "w"))
print("prompts", len(prompts))
