"""The logs of the new runs as small tables. One table per step: which response wrote which token, with which dose; and for every response its question, reward, length, environment, problem.
Two forms: `harmony` = the exam run (one row per response with the whole conversation as text in the chat format of gpt-oss, fields iteration, group_idx, traj_idx, total_reward, row.data_source, row.env_id, text);
`fields` = the substitute and its practice run (reasoning and response apart, fields step, qid, constraint, value, adv, reward, n_tokens).
Fallbacks (rules.md, 3): neither log holds token ids, probabilities or masks, so only these paths are programmed: the public tokenizer on the text, the dose guessed from the texts, everything that the model wrote, all responses trained."""
from base import guessed_dose
import numpy as np

START, ENDS = 200006, (200007, 200012, 200002)                             # marks of the chat format: a message begins, it ends (end, call, return)


class NotAsExpected(Exception):
    """the log lacks something without which no test is possible"""


def encode(tok, texts):
    """token ids of many texts, marks recognized, nothing added; few at a time, because the library keeps much beside the ids"""
    return [np.array(e.ids, np.int32) for i in range(0, len(texts), 16) for e in tok.encode_batch(texts[i:i + 16], add_special_tokens=False)]


def written(ids, role):
    """True where the model wrote: from the mark after "assistant" to the end of that message. role: ids of the word "assistant" """
    begin = np.flatnonzero(ids == START)
    own, k = np.zeros(len(ids), bool), len(role)
    for a, b in zip(begin, np.r_[begin[1:], len(ids)]):
        if (ids[a + 1:a + 1 + k] == role).all() and b - a > k:
            own[a + 1 + k:b] = True
    return own


def usable(rows, need, good):
    """a column that most rows lack ends it; single odd rows are dropped. -> rows, number of dropped ones"""
    lack = [k for k in need if sum(k in r for r in rows) <= .5 * len(rows)]
    if lack or not rows:
        raise NotAsExpected("no rows" if not rows else "fields missing: " + ", ".join(lack))
    whole = [r for r in rows if all(k in r for k in need) and good(r)]
    if len(whole) < .5 * len(rows):
        raise NotAsExpected("most rows lack a text or a reward")
    return whole, len(rows) - len(whole)


def number(x):
    return isinstance(x, (int, float)) and x == x and abs(x) < 1e6


def harmony(rows, tok, step):
    good = lambda r: r.get("split", "train") == "train" and isinstance(r["text"], str) and number(r["total_reward"]) and r["group_idx"] is not None
    rows, dropped = usable(rows, ("total_reward", "group_idx", "text"), good)
    role = np.array(tok.encode("assistant", add_special_tokens=False).ids)
    ids = encode(tok, [r["text"] for r in rows])
    own = [written(x, role) for x in ids]
    info = [r["row"] if isinstance(r.get("row"), dict) else {} for r in rows]
    label, problem = ([str(i.get(k, "")) for i in info] for k in ("data_source", "env_id"))
    group = [str(r["group_idx"]) for r in rows]
    twice = len({(r["group_idx"], r.get("traj_idx", i)) for i, r in enumerate(rows)}) < len(rows)
    if twice:
        group = [" ".join(x) for x in zip(group, label, problem)]                   # the same number twice: the numbers of the questions start anew for every environment
    check = dict(wrong_step=sum(r.get("iteration", step - 1) != step - 1 for r in rows), dropped=dropped, twice=int(twice))
    return ids, own, dict(group=np.unique(group, return_inverse=True)[1], reward=[r["total_reward"] for r in rows], label=label, problem=problem), check


def fields(rows, tok, step):
    if usable(rows, ("reward", "qid", "constraint", "reasoning", "response"), lambda r: number(r["reward"]))[1]:
        raise NotAsExpected("a row without a reward")                               # the places of the rows tell which question they belong to: none may be lacking
    a, b = encode(tok, [r["reasoning"] or "" for r in rows]), encode(tok, [r["response"] or "" for r in rows])
    ids = [np.r_[x, ENDS[0], START, y, ENDS[2]].astype(np.int32) for x, y in zip(a, b)]
    if len(rows) % 8:
        raise NotAsExpected("a question without its eight responses")
    group = np.repeat(np.arange(len(rows) // 8), 8)                                 # the program writes the eight responses of a question one after the other
    if any(len({(r["qid"], r["constraint"], str(r.get("value"))) for r in rows[i:i + 8]}) > 1 for i in range(0, len(rows), 8)):
        raise NotAsExpected("the rows of a question do not stand together")
    gap = [len(x) + len(y) - r["n_tokens"] for x, y, r in zip(a, b, rows) if "n_tokens" in r]
    adv = [r.get("adv") for r in rows]
    check = dict(tokens_logged_minus_counted=[float(-np.median(gap)), float(-np.quantile(gap, .1)), float(-np.quantile(gap, .9))]) if gap else {}
    return ids, [np.ones(len(x), bool) for x in ids], dict(group=group, reward=[r["reward"] for r in rows], label=[r["constraint"] for r in rows], problem=[str(r["qid"]) for r in rows], **({} if None in adv else {"adv": adv})), check


def table(ids, own, info, ordinary, dose):
    """entries (token, response, dose) of one step, sorted by token; per response the length. dose: `guess` or `count`"""
    start = np.r_[0, np.cumsum([len(x) for x in ids])]
    tokens, mine = np.concatenate(ids), np.concatenate(own)
    who = np.repeat(np.arange(len(ids)), np.diff(start))
    d = guessed_dose(tokens, start) if dose == "guess" else np.ones(len(tokens), np.float32)
    q = mine & (tokens < ordinary)
    key, at = np.unique(tokens[q].astype(np.int64) * len(ids) + who[q], return_inverse=True)
    w, first = np.unique(key // len(ids), return_index=True)
    return dict(w=w.astype(np.int32), rp=np.r_[first, len(key)].astype(np.int32), a=(key % len(ids)).astype(np.uint16), d=np.bincount(at, d[q]).astype(np.float32),
                L=np.bincount(who[q], minlength=len(ids)).astype(np.int32), surprise=float(d[q].mean()), **{k: np.array(v) for k, v in info.items()})


OCTAVE, LEAST = 6., .001                                                   # doses are kept as one byte: 6 steps for every doubling (12 %), from .001 on


def pack(t):
    """for the disk: doses as one byte; the numbers of the responses as distances to the one before, low and high byte apart, because that presses better"""
    code = np.clip(np.rint(OCTAVE * np.log2(np.maximum(t["d"], LEAST) / LEAST)), 0, 255).astype(np.uint8)
    far = np.diff(t["a"].astype(np.int64), prepend=0) % len(t["L"])
    return {**{k: v for k, v in t.items() if k not in ("a", "d")}, "code": code, "low": (far & 255).astype(np.uint8), "high": (far >> 8).astype(np.uint8)}


def unpack(z):
    """-> responses and doses of all entries"""
    far = z["low"].astype(np.int64) + 256 * z["high"].astype(np.int64)
    return (np.cumsum(far) % len(z["L"])).astype(np.uint16), (LEAST * 2. ** (np.arange(256) / OCTAVE)).astype(np.float32)[z["code"]]


FORMS = {"harmony": harmony, "fields": fields}


def tokenizer(file):
    import os
    os.environ["TOKENIZERS_PARALLELISM"], os.environ["RAYON_NUM_THREADS"] = "false", "1"
    from tokenizers import Tokenizer
    return Tokenizer.from_file(str(file))
