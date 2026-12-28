"""How conversations become the trained text: chat forms, and the way LLaMA-Factory cuts and joins turns. A module."""

from library import *

PN = dict(
    sys="p0a system text",
    frame="p0b frame: role marks, end signs, line breaks between turns",
    q="p1 question or user turns",
    tool="p2 tool output",
    et="p3a earlier assistant turns: thinking",
    es="p3b earlier assistant turns: speech and calls",
    lt="p4 thinking of the last assistant turn",
    la="p5 answer of the last assistant turn",
)
FULL = ["sys", "frame", "q", "tool", "et", "es", "lt", "la"]
Q25 = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."


def names(keys):
    return [PN[k] for k in keys]


def split_think(x, o="<think>", c="</think>"):
    """(thinking with its marks, rest)"""
    if c in x:
        a, b = x.split(c, 1)
        return a + c, b
    return "", x


def chatml(turns, P, system=None, think=("<think>", "</think>"), tail="<|im_end|>\n", last_tail=None):
    """whole text of a ChatML conversation as pieces (text, part, turn). turns=[(role, text)], roles: system, user, tool, assistant. P: key -> number of the part"""
    out = []
    n = 0
    if turns and turns[0][0] == "system":
        system, turns = turns[0][1], turns[1:]
    if system is not None:
        out += [("<|im_start|>system\n", P["frame"], 0), (system, P["sys"], 0), (tail, P["frame"], 0)]
    A = [i for i, (r, _) in enumerate(turns) if r == "assistant"]
    last = A[-1] if A else -1
    for i, (r, x) in enumerate(turns):
        n = i + 1
        e = tail if (i < len(turns) - 1 or last_tail is None) else last_tail
        if r == "assistant":
            a, b = split_think(x, *think) if think else ("", x)
            out.append(("<|im_start|>assistant\n", P["frame"], n))
            if a:
                out.append((a, P["lt"] if i == last else P["et"], n))
            out += [(b, P["la"] if i == last else P["es"], n), (e, P["frame"], n)]
        else:
            out += [
                (f"<|im_start|>{'user' if r in ('user', 'tool') else r}\n", P["frame"], n),
                (x, P["tool"] if r == "tool" else P["q"], n),
                (e, P["frame"], n),
            ]
    return out


# ---- LLaMA-Factory: every question (with the role mark of the answer behind it) and every answer are tokenised on their own; the cut works pair by pair
def infer(source, target, left):
    if target * 2 < left:
        m = left
    elif source * 2 < left:
        m = left - source
    else:
        m = int(left * (target / (source + target)))
    t = min(m, target)
    return min(max(left - t, 0), source), t


class LF:
    """pieces of a turn -> token numbers with parts; window(pairs, cut) as in LLaMA-Factory"""

    def __init__(s, t):
        s.t = t

    def enc(s, pieces):
        """one string made of pieces, tokenised in one go"""
        x = "".join(p[0] for p in pieces)
        e = s.t.encode(x, add_special_tokens=False)
        ids = np.array(e.ids, np.int64)
        off = np.array(e.offsets, np.int64).reshape(-1, 2)
        ends = np.cumsum([len(p[0]) for p in pieces])
        k = np.minimum(np.searchsorted(ends, off[:, 0], side="right"), len(pieces) - 1)
        return ids, np.array([p[1] for p in pieces], np.int64)[k], np.array([p[2] for p in pieces], np.int64)[k]

    def window(s, pairs, cut, begin=0):
        """pairs=[(source, target)], each a triple of arrays; returns the joined arrays inside the window and the length without a cut"""
        out = []
        total = begin
        whole = begin + sum(len(a[0]) + len(b[0]) for a, b in pairs)
        for a, b in pairs:
            if cut and total >= cut:
                break
            n, m = infer(len(a[0]), len(b[0]), cut - total) if cut else (len(a[0]), len(b[0]))
            out += [tuple(v[:n] for v in a), tuple(v[:m] for v in b)]
            total += n + m
        return tuple(np.concatenate([o[k] for o in out]) for k in range(3)), whole


# ---- a finished ChatML text (rendered by a chat template) -> pieces
MARK = re.compile(r"<\|im_start\|>(\w+)\n?")


def parse_chatml(x, P, later_user_is_tool=False, think=("<think>", "</think>"), toolmark="<tool_response>"):
    """pieces (text, part, turn) whose texts together are exactly x. Turn 0 = system, then 1, 2, ... in order"""
    out = []
    M = [m for m in MARK.finditer(x)]
    asst = [i for i, m in enumerate(M) if m.group(1) == "assistant"]
    last = asst[-1] if asst else -1
    n = 0
    users = 0
    if not M:
        return [(x, P["q"], 0)]
    if M[0].start() > 0:
        out.append((x[: M[0].start()], P["frame"], 0))
    for i, m in enumerate(M):
        end = M[i + 1].start() if i + 1 < len(M) else len(x)
        body = x[m.end() : end]
        k = body.rfind("<|im_end|>")
        tail = body[k:] if k >= 0 else ""
        body = body[:k] if k >= 0 else body
        r = m.group(1)
        if r != "system" or i > 0:
            n += 1
        out.append((m.group(0), P["frame"], n))
        if r == "system":
            out.append((body, P["sys"], n))
        elif r == "assistant":
            a, b = split_think(body, *think) if think else ("", body)
            if a:
                j = len(b) - len(b.lstrip("\n"))
                out += [(a, P["lt"] if i == last else P["et"], n), (b[:j], P["frame"], n)]
                b = b[j:]
            out.append((b, P["la"] if i == last else P["es"], n))
        else:
            users += 1
            t = r == "tool" or (toolmark and body.startswith(toolmark)) or (later_user_is_tool and users > 1)
            out.append((body, P["tool"] if t else P["q"], n))
        if tail:
            out.append((tail, P["frame"], n))
    return [p for p in out if p[0]]


class IDs:
    """the same for token numbers: finds the marks in a row of token numbers"""

    def __init__(s, t, think=True):
        g = lambda w: t.token_to_id(w)
        s.t = t
        s.a, s.z = g("<|im_start|>"), g("<|im_end|>")
        s.o, s.c = (g("<think>"), g("</think>")) if think else (None, None)
        s.nl = {i for i in range(t.get_vocab_size()) if False}
        s.role = {t.encode(r, add_special_tokens=False).ids[0]: r for r in ("system", "user", "assistant", "tool")}
        nl = t.encode("\n", add_special_tokens=False).ids
        assert len(nl) == 1
        s.n = nl[0]
        s.nn = [
            t.encode(k, add_special_tokens=False).ids[0]
            for k in ("\n", "\n\n", "\n\n\n")
            if len(t.encode(k, add_special_tokens=False).ids) == 1
        ]
        r = t.encode("<tool_response>", add_special_tokens=False).ids
        s.tr = r[0] if len(r) == 1 else None

    def parts(s, ids, P, later_user_is_tool=False):
        L = len(ids)
        pa = np.full(L, P["frame"], np.int64)
        tu = np.zeros(L, np.int64)
        st = np.flatnonzero(ids == s.a)
        en = np.append(st[1:], L)
        R = [s.role.get(int(ids[i + 1]), "?") if i + 1 < L else "?" for i in st]
        A = [i for i, r in enumerate(R) if r == "assistant"]
        last = A[-1] if A else -1
        n = 0
        users = 0
        for i, (a, b, r) in enumerate(zip(st, en, R)):
            if r != "system" or i > 0:
                n += 1
            tu[a:b] = n
            z = np.flatnonzero(ids[a:b] == s.z)
            e = a + z[-1] if len(z) else b
            q = a + 3  # mark, role, line break; then the content up to the end sign
            if r == "?":
                raise ValueError("unknown role")
            if r == "system":
                pa[q:e] = P["sys"]
            elif r == "assistant":
                k = q
                c = np.flatnonzero(ids[q:e] == s.c) if s.c is not None else []
                if len(c):
                    k = q + c[0] + 1
                    pa[q:k] = P["lt"] if i == last else P["et"]
                    while k < e and int(ids[k]) in s.nn:
                        k += 1
                pa[k:e] = P["la"] if i == last else P["es"]
            else:
                users += 1
                t = r == "tool" or (s.tr is not None and q < e and int(ids[q]) == s.tr) or (later_user_is_tool and users > 1)
                pa[q:e] = P["tool"] if t else P["q"]
        return pa, tu
