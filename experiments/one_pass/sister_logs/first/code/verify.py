"""Are the files for the card what they should be? Every answer is put back into text and held against the hash of the published text; prompts begin and end as the model's chat form asks; no score, no kind.   python verify.py"""
import os, sys
os.environ["TOKENIZERS_PARALLELISM"] = "false"; os.environ["OMP_NUM_THREADS"] = "1"; sys.dont_write_bytecode = True
import json, hashlib
import numpy as np
from tokenizers import Tokenizer
ME = "/tmp/claude-0/s/625040582971/scratchpad/plan89/texts/"; tok = Tokenizer.from_file("/tmp/claude-0/s/625040582971/scratchpad/plan18/map/dl/qwen/Qwen3.8-27B.tokenizer.json")
KEYS = {"ask", "ask_n", "say", "say_n", "asked", "number", "step"}; START, END, THINK = (tok.token_to_id(x) for x in ("<|im_start|>", "<|im_end|>", "<think>"))
seen = set()
for folder, k in (("card", "key.json"), ("card_more", "key_more.json")):
    key, mine = json.load(open(ME + k)), set()
    for run in "AB":
        for first in (1, 11):
            with np.load(f"{ME}{folder}/{run}_{first}{'more' * (folder != 'card')}.npz", allow_pickle=False) as z: d = {a: z[a] for a in z.files}
            assert set(d) == KEYS and all(v.dtype == np.int32 for v in d.values()); n, m = d["say_n"], d["ask_n"]; assert n.sum() == len(d["say"]) and m.sum() == len(d["ask"]) and len(n) == len(d["asked"]) == len(d["number"]) == len(d["step"])
            say, ask = np.split(d["say"], np.cumsum(n)[:-1]), np.split(d["ask"], np.cumsum(m)[:-1]); same = 0; order = []
            for a, w, x, s in zip(d["asked"], say, d["number"], d["step"]):
                v = key[str(x)]; assert (v["run"], v["first"], v["step"], v["tokens"]) == (run, first, s, len(w)) and first <= s < first + 10 and v["prompt_tokens"] == m[a]
                text = tok.decode(w.tolist(), skip_special_tokens=False); same += hashlib.sha1(text.encode("utf-8", "surrogatepass")).hexdigest() == v["sha"]; order.append("won lost cut".split().index(v["kind"]))
                assert v["score"] == (v["kind"] == "won") and (v["tokens"] >= 16384 if v["kind"] == "cut" else v["tokens"] < 15984 and v["closed"]) and not np.isin(w, (START, END)).any(); mine.add(int(x))
                p = tok.decode(ask[a].tolist(), skip_special_tokens=False); q = tok.decode(ask[a].tolist(), skip_special_tokens=True)
                assert p.startswith("<|im_start|>system\n") and p.endswith("<|im_end|>\n<|im_start|>assistant\n<think>\n") and hashlib.sha1(q.encode()).hexdigest()[:12] == v["question"]
            print(f"{folder}/{run}_{first}{'more' * (folder != 'card')}.npz: {len(n)} answers, {n.sum()} tokens, {len(m)} prompts; "
                  f"text of the answer = published text (sha1) in {same} of {len(n)}; prompt without marks = published prompt in all; order of kinds {order}")
    assert mine == {int(x) for x in key} and not mine & seen; seen |= mine
    if folder == "card":
        t = {}
        for v in key.values(): t.setdefault((v["run"], v["first"], v["question"]), []).append(v["kind"])
        assert all(sorted(x) == ["cut", "lost", "won"] for x in t.values()); print("one answer of each kind in all", len(t), "questions")
hashes = [v["sha"] + v["run"] for f in ("key.json", "key_more.json") for v in json.load(open(ME + f)).values()]; print("answers that stand twice:", len(hashes) - len(set(hashes)))
