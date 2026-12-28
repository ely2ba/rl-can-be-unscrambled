"""Small tests with made-up rows that have exactly the columns of the exam log (names and types from look/schema_look.log): what counts as written by the model, how a missing field is noticed, the guessed chances against a slow program.
    python rehearsal/test_reader.py"""
import collections
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
from base import guess
import numpy as np
import runs
from texts import FORMS, NotAsExpected, pack, table, tokenizer, unpack

tok = tokenizer(Path(runs.SCRATCH) / "plan12/wants/families/refs/tok_openai__gpt-oss-20b.json")
SAID = ["I should read `task.txt` first.", "{\"command\": \"cat task.txt\"}", "Zebra quokka, that is all."]
TOOL = "Umbrella: print the sum of two numbers"


def row(i, g, j, reward):
    text = ("<|start|>system<|message|>You are ChatGPT.<|end|><|start|>developer<|message|>One command at a time.<|end|><|start|>user<|message|>Solve it, assistant.<|end|>"
            f"<|start|>assistant<|channel|>analysis<|message|>{SAID[0]}<|end|><|start|>assistant<|channel|>commentary to=functions.bash <|constrain|>json<|message|>{SAID[1]}<|call|>"
            f"<|start|>functions.bash to=assistant<|channel|>commentary<|message|>{TOOL}<|end|><|start|>assistant<|channel|>final<|message|>{SAID[2]}<|return|>")
    turn = {"turn": 0, "tool_call/invalid_json": 0., "tool_call/salvaged": 0., "reward": reward, "sandbox_error": False, "score": reward, "reward/length_reward": 0,
            "reward/format_reward": .5, "other_metrics/valid_code": True, "reward_mentions/num_all": 0}
    return dict(split="train", iteration=i, group_idx=g, traj_idx=j, sampling_client_step=i - 1, row=dict(data_source="control/fake_secret", env_id="x1"), total_reward=reward, turns=[turn, turn], text=text)


def slow(tokens, start, sizes=(1, 2, 3, 5, 8, 12, 20), mix=2.):
    out = np.zeros(len(tokens))
    R = [tokens[a:b].tolist() for a, b in zip(start, start[1:])]

    def add(C, t, i):
        for m in sizes:
            if m <= i:
                C[tuple(t[i - m:i])] += 1
                C[tuple(t[i - m:i]), t[i]] += 1
    for r, me in enumerate(R):
        C = collections.Counter()
        for q, t in enumerate(R):
            for i in range(len(t) if q != r else 0):
                add(C, t, i)
        for i in range(len(me)):
            p = 0.
            for m in sizes:
                if m <= i:
                    p = (C[tuple(me[i - m:i]), me[i]] + mix * p) / (C[tuple(me[i - m:i])] + mix)
            out[start[r] + i] = p
            add(C, me, i)
    return out


rows = [row(6, g, j, 5.5 if (g + j) % 3 else -5.) for g in range(3) for j in range(16)]
ids, own, info, check = FORMS["harmony"](rows, tok, 7)
said = tok.decode(ids[0][own[0] & (ids[0] < 199998)].tolist())
assert all(s in said for s in SAID) and TOOL not in said and "ChatGPT" not in said and "Solve it" not in said, said
assert check["wrong_step"] == 0 and FORMS["harmony"](rows, tok, 9)[3]["wrong_step"] == 48
t = table(ids, own, info, 199998, "count")
zebra = tok.encode(SAID[2], add_special_tokens=False).ids
assert t["L"].tolist() == [int((o & (i < 199998)).sum()) for i, o in zip(ids, own)] and all(z in t["w"] for z in zebra) and t["w"].max() < 199998
assert t["d"].sum() == t["L"].sum() and (np.diff(t["w"]) > 0).all() and t["rp"][-1] == len(t["a"]) and set(t["label"]) == {"control/fake_secret"}
t["d"] = np.exp(np.random.default_rng(1).uniform(-6, 6, len(t["d"])))
who, dose = unpack(pack(t))
assert (who == t["a"]).all() and np.abs(dose / t["d"] - 1).max() < .06
for lack in ("total_reward", "text", "group_idx"):
    try:
        FORMS["harmony"]([{k: v for k, v in r.items() if k != lack} for r in rows], tok, 7)
        raise SystemExit("a missing field was not noticed: " + lack)
    except NotAsExpected:
        pass
odd = [dict(rows[0], text=None), dict(rows[1], total_reward=None), *rows[2:]]            # single odd rows are dropped and counted
i2, _, n2, c2 = FORMS["harmony"](odd, tok, 7)
assert len(i2) == len(rows) - 2 and c2["dropped"] == 2 and np.bincount(n2["group"]).tolist() == [14, 16, 16]
twice = rows + [dict(r, row=dict(data_source="control/other", env_id="x2")) for r in rows]   # numbers of questions that start anew for every environment
assert np.bincount(FORMS["harmony"](twice, tok, 7)[2]["group"]).tolist() == [16] * 6
dice = np.random.default_rng(0)
x, st = dice.integers(0, 6, 900).astype(np.int32), np.r_[0, 200, 200, 500, 900]
assert np.abs(guess(x, st) - slow(x, st)).max() < 1e-5
x[500:700] = x[200:400]                                                    # long repeats, so that the long contexts matter, too
assert np.abs(guess(x, st) - slow(x, st)).max() < 1e-5
assert np.abs(guess(x, st, (1, 2, 3, 4)) - slow(x, st, (1, 2, 3, 4))).max() < 1e-5
big = dice.integers(0, 50000, 200000).astype(np.int32)                     # a table that may not grow: fewer contexts instead of an error
assert np.abs(guess(big, np.r_[0, 90000, 200000], bits=21) - guess(big, np.r_[0, 90000, 200000], (1, 2, 3, 4))).max() == 0
few = [dict(step=1, qid=str(q), constraint="lowercase", value=None, base_acc=.5, n_tokens=20, adv=.1, reward=float(j % 2), reasoning="some thoughts here", response="ANSWER: B") for q in range(2) for j in range(8)]
i2, o2, n2, _ = FORMS["fields"](few, tok, 1)
assert len(i2) == 16 and n2["group"].tolist() == [0] * 8 + [1] * 8
print("all tests passed:", len(rows), "made-up rows;", int(t["L"][0]), "of", len(ids[0]), "tokens of a response count as written by the model")
