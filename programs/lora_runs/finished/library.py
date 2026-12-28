"""Tools for the programs of this folder: public files piece by piece, tokenizers, word counts by parts of the text, fingerprints of the
rows of an input embedding. A module.

Every whole text is cut into tokens once; each token gets the part and the turn in which its first letter stands. Then the text is cut
to the length that was trained, and counted. Nothing whole is stored, nothing pickled is opened.

writes  WORK/finished/work/: tok/ (tokenizers), h/ (fingerprints), c/ (counts)"""

import os
from pathlib import Path

WORK = Path(os.environ.get("WORK", "work"))

for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "RAYON_NUM_THREADS"):
    os.environ[k] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import hashlib
import io
import json
import re
import struct
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import zlib

import numpy as np
from tokenizers import Tokenizer

S = f"{WORK}/finished/set/"
W = f"{WORK}/finished/work/"
HF = "https://huggingface.co/"
UA = {"User-Agent": "python-client"}
PINS = json.loads((Path(__file__).resolve().parent / "pins.json").read_text())  # exact revision of every repository
for d in (S, W + "h", W + "tok", W + "c"):
    os.makedirs(d, exist_ok=True)


# ---------- reading from the hub
def get(url, a=None, b=None, tries=10):
    h = dict(UA)
    if b is not None:
        h["Range"] = f"bytes={a}-{b - 1}"
    p = 3
    for _ in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=80) as r:
                x = r.read()
            if b is None or len(x) == b - a:
                return x
        except urllib.error.HTTPError as e:
            if e.code in (400, 401, 403, 404, 416):
                raise
            if e.code == 429:
                p *= 2
        except Exception:
            pass
        time.sleep(p)
        p = min(300, 2 * p)
    raise OSError("gave up " + url[:120])


def url(repo, path, rev="main"):
    rev = PINS.get(repo, rev) if rev == "main" else rev
    return f"{HF}{repo}/resolve/{urllib.parse.quote(rev, safe='')}/{urllib.parse.quote(path)}"


def js(u):
    return json.loads(get(u))


def tree(repo, rev="main", sub=""):
    rev = PINS.get(repo, rev) if rev == "main" else rev
    k = "datasets" if repo.startswith("datasets/") else "models"
    r = repo.replace("datasets/", "", 1)
    u = f"{HF}api/{k}/{r}/tree/{urllib.parse.quote(rev, safe='')}{'/' + urllib.parse.quote(sub) if sub else ''}?recursive=true&limit=1000"
    out = []
    while u:
        p = 5
        for _ in range(9):
            try:
                with urllib.request.urlopen(urllib.request.Request(u, headers=UA), timeout=60) as q:
                    b = q.read()
                    link = q.headers.get("Link") or ""
                break
            except urllib.error.HTTPError as e:
                if e.code != 429 and e.code < 500:
                    raise
            except OSError:
                pass
            time.sleep(p)
            p *= 2
        out += [(x["path"], x.get("size", 0)) for x in json.loads(b) if x["type"] == "file"]
        m = re.search(r'<([^>]+)>;\s*rel="next"', link)
        u = m.group(1) if m else None
    return out


def stream(u, start=0):
    at = start
    size = None
    p = 3
    while size is None or at < size:
        try:
            with urllib.request.urlopen(urllib.request.Request(u, headers={**UA, "Range": f"bytes={at}-"}), timeout=80) as r:
                if size is None:
                    c = r.headers.get("Content-Range")
                    size = int(c.split("/")[1]) if c else int(r.headers.get("Content-Length"))
                while True:
                    x = r.read(1 << 20)
                    if not x:
                        break
                    at += len(x)
                    p = 3
                    yield x
        except urllib.error.HTTPError as e:
            if e.code in (401, 403, 404, 416):
                raise
            time.sleep(p)
            p *= 2
        except Exception:
            time.sleep(p)
            p *= 2
        if p > 1500:
            raise OSError("gave up " + u[:100])


def lines(repo, path, rev="main"):
    s = stream(url(repo, path, rev))
    if path.endswith(".gz"):
        d = zlib.decompressobj(31)
        s = (d.decompress(x) for x in s)
    if path.endswith((".zst", ".zstd")):
        import pyarrow as pa

        raise NotImplementedError
    rest = []
    for x in s:
        if b"\n" not in x:
            rest.append(x)
            continue
        a, b = x.split(b"\n", 1)
        one = b"".join(rest) + a
        if one.strip():
            yield json.loads(one)
        *full, last = b.split(b"\n")
        for l in full:
            if l.strip():
                yield json.loads(l)
        rest = [last]
    one = b"".join(rest)
    if one.strip():
        yield json.loads(one)


def biglist(repo, path, rev="main"):
    """elements of one json list, one after the other"""
    import codecs

    d = json.JSONDecoder()
    dec = codecs.getincrementaldecoder("utf-8")()
    buf = ""
    started = False
    need = 0
    for x in stream(url(repo, path, rev)):
        buf += dec.decode(x)
        if len(buf) < need:
            continue
        i = 0
        if not started:
            i = buf.index("[") + 1
            started = True
        while True:
            while i < len(buf) and buf[i] in " \t\r\n,":
                i += 1
            if i >= len(buf) or buf[i] == "]":
                break
            try:
                v, j = d.raw_decode(buf, i)
            except json.JSONDecodeError:
                need = min(2 * (len(buf) - i), len(buf) - i + (8 << 20))
                break
            if j >= len(buf) - 1 and not isinstance(v, (dict, list, str)):
                break
            yield v
            i = j
            need = 0
        buf = buf[i:]


class RangeFile(io.RawIOBase):
    def __init__(s, u, size=None, piece=4 << 20):
        s.url = u
        s.pos = 0
        s.piece = piece
        s.a = 0
        s.buf = b""
        if size is None:
            p = 3
            for _ in range(9):
                try:
                    with urllib.request.urlopen(urllib.request.Request(u, headers={**UA, "Range": "bytes=0-0"}), timeout=60) as r:
                        size = int(r.headers["Content-Range"].split("/")[1])
                        break
                except urllib.error.HTTPError as e:
                    if e.code in (401, 403, 404):
                        raise
                except OSError:
                    pass
                time.sleep(p)
                p *= 2
        s.size = size

    def readable(s):
        return True

    def seekable(s):
        return True

    def tell(s):
        return s.pos

    def seek(s, o, w=0):
        s.pos = o if w == 0 else s.pos + o if w == 1 else s.size + o
        return s.pos

    def read(s, n=-1):
        if n is None or n < 0:
            n = s.size - s.pos
        n = min(n, s.size - s.pos)
        if n <= 0:
            return b""
        a, b = s.pos, s.pos + n
        if not (a >= s.a and b <= s.a + len(s.buf)):
            e = min(s.size, max(b, a + s.piece))
            s.buf = get(s.url, a, e)
            s.a = a
        out = s.buf[a - s.a : b - s.a]
        s.pos = b
        return out

    def readinto(s, b):
        x = s.read(len(b))
        b[: len(x)] = x
        return len(x)


def pqfile(repo, path, rev="main", size=None):
    import pyarrow.parquet as pq

    return pq.ParquetFile(RangeFile(url(repo, path, rev), size), buffer_size=4 << 20, pre_buffer=False)


def parquet(repo, path, columns=None, rev="main", batch=50, size=None):
    f = pqfile(repo, path, rev, size)
    for b in f.iter_batches(batch_size=batch, columns=columns):
        yield from b.to_pylist()


def rows(repo, path, columns=None, rev="main", batch=50):
    return (
        parquet(repo, path, columns, rev, batch)
        if path.endswith(".parquet")
        else lines(repo, path, rev)
        if path.endswith((".jsonl", ".jsonl.gz", ".jl"))
        else biglist(repo, path, rev)
    )


def allparquet(d, cols=None, part="", rev="main", batch=30):
    for f, z in tree(d, rev):
        if part in f and f.endswith(".parquet"):
            yield from parquet(d, f, cols, rev, batch, z)


# ---------- tokenizers
# name: repository, first 16 digits of the SHA-256 of the file that we used
TOKENIZERS = {
    "qwen25": ("Qwen/Qwen2.5-32B-Instruct", "c0382117ea329cdf"),
    "r1q": ("deepseek-ai/DeepSeek-R1-Distill-Qwen-32B", "88145e3c3249adc2"),
    "qwq": ("Qwen/QwQ-32B", "19564a48c4f71a2a"),
    "qwen3": ("Qwen/Qwen3-32B", "aeb13307a71acd8f"),
    "qwen35": ("Qwen/Qwen3.5-27B", "5f9e4d4901a92b99"),
    "llama3": ("unsloth/Meta-Llama-3.1-70B-Instruct", "79e3e522635f3171"),
    "sysyi": ("Lichang-Chen/yi-34b-v0.1", "93f9bac0273e8153"),
    "zephyr": ("HuggingFaceH4/zephyr-orpo-141b-A35b-v0.1", "fc4f0bd70b370931"),
}


def tokfile(name):
    """a tokenizer.json, fetched once"""
    q = W + "tok/" + name + ".json"
    repo, digest = TOKENIZERS[name]
    if not os.path.exists(q):
        open(q, "wb").write(get(url(repo, "tokenizer.json")))
    if hashlib.sha256(open(q, "rb").read()).hexdigest()[:16] != digest:
        print("another tokenizer than ours:", name)
    return q


def tok(name):
    t = Tokenizer.from_file(tokfile(name))
    t.no_truncation()
    t.no_padding()
    return t


# ---------- counting by parts
class Parts:
    """parts = names of the parts; V = rows of the matrix; cut = how many tokens of a text were used; sources = names, if the texts come from several sources.
    add(pieces, src): pieces = [(text, part, turn)] of ONE text, in order. The whole text is tokenised once; a token belongs to the piece in which its first letter stands; tokens that reach over the border of two different parts get the part 'border'."""

    def __init__(s, t, parts, V, cut=None, sources=None, batch=16, own=True):
        s.t = t
        s.parts = list(parts) + ["border: tokens that reach over two parts"]
        s.P = len(s.parts)
        s.V = V
        s.cut = cut
        s.src = list(sources) if sources else ["all"]
        n = s.P * V
        s.count = np.zeros((len(s.src), n), np.int32)
        s.texts = np.zeros((len(s.src), n), np.int32)
        s.any = np.zeros(V, np.int32)
        s.early = np.full(V, 2**31 - 1, np.int32)
        s.seen = np.zeros(V, bool)
        s.whole = np.zeros(V, bool)
        s.who = np.full(V, -1, np.int32)
        s.D = []
        s.info = []
        s.B = []
        s.batch = batch
        s.own = own
        s.time = time.time()
        s.ntok = 0
        s.badsum = 0

    def add(s, pieces, src=0):
        s.B.append((pieces, src))
        if len(s.B) >= s.batch:
            s.flush()

    def flush(s):
        if not s.B:
            return
        T = ["".join(p[0] for p in q) for q, _ in s.B]
        E = s.t.encode_batch(T, add_special_tokens=False)
        for (q, src), x, e in zip(s.B, T, E):
            ids = np.array(e.ids, np.int64)
            off = np.array(e.offsets, np.int64).reshape(-1, 2)
            ends = np.cumsum([len(p[0]) for p in q])
            part = np.array([p[1] for p in q], np.int64)
            turn = np.array([p[2] for p in q], np.int64)
            k = np.searchsorted(ends, off[:, 0], side="right")
            k = np.minimum(k, len(q) - 1)
            pa = part[k]
            tu = turn[k]
            last = np.minimum(np.searchsorted(ends, np.maximum(off[:, 1] - 1, off[:, 0]), side="right"), len(q) - 1)
            over = part[last] != pa
            pa = np.where(over, s.P - 1, pa)
            s.ids(ids, pa, tu, src)
        s.B = []

    def ids(s, ids, pa, tu, src=0):
        """one text as token numbers with part and turn"""
        i = len(s.info)
        L = len(ids)
        full = np.unique(ids)
        s.whole[full] = True
        if s.cut:
            ids, pa, tu = ids[: s.cut], pa[: s.cut], tu[: s.cut]
        s.ntok += len(ids)
        u, c = np.unique(pa * s.V + ids, return_counts=True)
        s.count[src][u] += c.astype(np.int32)
        s.texts[src][u] += 1
        w, f = np.unique(ids, return_index=True)
        s.any[w] += 1
        s.early[w] = np.minimum(s.early[w], f.astype(np.int32))
        s.seen[ids[:-1]] = True
        pc = np.bincount(pa, minlength=s.P)
        s.info.append((L, len(ids), int(tu.max()) if len(tu) else -1, src, *pc.tolist()))
        if s.own:
            h = s.who[w]
            new = w[h == -1]
            s.who[w[h >= 0]] = -2
            s.who[new] = i
            if len(new):
                m = np.isin(ids, new, assume_unique=False)
                pos = np.flatnonzero(m)
                key = (ids[pos] * 64 + pa[pos]) * 100000 + np.clip(tu[pos], 0, 99999)
                k, f, c = np.unique(key, return_index=True, return_counts=True)
                a = np.stack([np.full(len(k), i), k // 100000 // 64, (k // 100000) % 64, k % 100000, pos[f], c], 1).astype(np.int32)
                s.D.append(a)
                if len(s.D) >= 400:
                    s.D = [s.prune()]
        if (i + 1) % 500 == 0 and time.time() - getattr(s, "said", 0) > 20:
            s.said = time.time()
            print("   ", i + 1, "texts", s.ntok, "tokens", round(time.time() - s.time), "s", flush=True)

    def prune(s):
        a = np.concatenate(s.D) if s.D else np.zeros((0, 6), np.int32)
        return a[s.who[a[:, 1]] == a[:, 0]]

    def save(s, name, extra=None):
        s.flush()
        a = s.prune()
        n, V = s.P, s.V
        c = s.count.reshape(len(s.src), n, V)
        t = s.texts.reshape(len(s.src), n, V)
        out = dict(
            parts=np.array(s.parts),
            count=c.sum(0),
            texts=t.sum(0),
            texts_any=s.any,
            first_place=s.early,
            in_window_but_last=s.seen,
            in_whole_text=s.whole,
            own=a,
            own_columns=np.array(["text", "word", "part", "turn", "first place in the text", "times"]),
            info=np.array(s.info, np.int32),
            info_columns=np.array(
                ["tokens of the whole text", "tokens used", "last turn", "source"] + ["tokens in " + p.split(":")[0] for p in s.parts]
            ),
        )
        if len(s.src) > 1:
            out.update(sources=np.array(s.src), count_by_source=c, texts_by_source=t)
        if extra:
            out.update(extra)
        f = W + "c/" + name + ".npz"
        np.savez_compressed(f, **out)
        C = out["count"]
        one = (C > 0).sum(0) == 1
        print(
            name,
            "texts",
            len(s.info),
            "tokens used",
            s.ntok,
            "different words",
            int((C.sum(0) > 0).sum()),
            "| words of one part only:",
            {p.split(":")[0]: int(((C[i] > 0) & one).sum()) for i, p in enumerate(s.parts)},
            "| own words of single texts",
            len(np.unique(a[:, 1])),
            "in",
            len(np.unique(a[:, 0])),
            "texts |",
            round(os.path.getsize(f) / 1e6, 2),
            "MB",
            round(time.time() - s.time),
            "s",
            flush=True,
        )
        return out


# ---------- fingerprints of the rows of an input table (blake2b of the exact bytes, 8 bytes)
WD = {"BF16": 2, "F16": 2, "F32": 4}
NAMES = [
    "model.embed_tokens.weight",
    "model.language_model.embed_tokens.weight",
    "language_model.model.embed_tokens.weight",
    "transformer.wte.weight",
    "backbone.embeddings.weight",
    "embed_tokens.weight",
    "language_model.embed_tokens.weight",
]


def head(u):
    n = struct.unpack("<Q", get(u, 0, 8))[0]
    return json.loads(get(u, 8, 8 + n)), 8 + n


def wmap(repo, rev="main"):
    try:
        return js(url(repo, "model.safetensors.index.json", rev))["weight_map"]
    except urllib.error.HTTPError as e:
        if e.code != 404:
            raise
    F = [f for f, _ in tree(repo, rev) if f.endswith(".safetensors")]
    out = {}
    try:
        m = {k: v.replace(".bin", ".safetensors") for k, v in js(url(repo, "pytorch_model.bin.index.json", rev))["weight_map"].items()}
    except urllib.error.HTTPError as e:
        if e.code != 404:
            raise
        m = None
    if m is not None:
        for g in (lambda v: v, lambda v: v.replace("pytorch_model", "model")):
            if all(g(v) in F for v in set(m.values())):
                return {k: g(v) for k, v in m.items()}
    for f in F:
        out.update({k: f for k in head(url(repo, f, rev))[0] if k != "__metadata__"})
    return out


def where(repo, name, rev="main", wm=None):
    """file, first byte, number form and shape of one tensor"""
    wm = wm or wmap(repo, rev)
    f = wm[name]
    h, o = head(url(repo, f, rev))
    e = h[name]
    return dict(
        tensor=name, file=f, first_byte=o + e["data_offsets"][0], last_byte=o + e["data_offsets"][1], dtype=e["dtype"], shape=e["shape"]
    )


def values(raw, dt):
    return (
        (np.frombuffer(raw, np.uint16).astype(np.uint32) << 16).view(np.float32)
        if dt == "BF16"
        else np.frombuffer(raw, np.float16).astype(np.float32)
        if dt == "F16"
        else np.frombuffer(raw, np.float32)
    )


def prints(repo, name, rev="main", forms=None, step=24_000_000, tensor=None):
    """one 8-byte fingerprint for each row of the input table, streamed; work/h/name.npz"""
    out = W + "h/" + name + ".npz"
    if os.path.exists(out):
        return
    import torch

    torch.set_num_threads(1)
    wm = wmap(repo, rev)
    n = tensor or next(x for x in NAMES if x in wm)
    w = where(repo, n, rev, wm)
    V, d = w["shape"]
    dt = w["dtype"]
    u = url(repo, w["file"], rev)
    forms = forms or [dt]
    R = {f: np.zeros(V, np.uint64) for f in forms}
    k = max(1, step // (d * WD[dt]))
    t = time.time()
    for i in range(0, V, k):
        j = min(V, i + k)
        raw = get(u, w["first_byte"] + i * d * WD[dt], w["first_byte"] + j * d * WD[dt])
        for f in forms:
            if f == dt:
                y = np.frombuffer(raw, np.uint8).reshape(j - i, -1)
            else:
                x = values(raw, dt)
                y = (
                    x.reshape(j - i, d)
                    if f == "F32"
                    else (x.astype(np.float16) + 0).reshape(j - i, d)
                    if f == "F16"
                    else torch.from_numpy(x.copy()).to(torch.bfloat16).view(torch.int16).numpy().reshape(j - i, d)
                )
            R[f][i:j] = [int.from_bytes(hashlib.blake2b(r.tobytes(), digest_size=8).digest(), "little") for r in y]
        if (i // k) % 20 == 0:
            print("   ", name, j, "of", V, round(time.time() - t), "s", flush=True)
    np.savez(out, **R)
    print("fingerprints", repo, rev, dt, w["shape"], n, forms, round(time.time() - t), "s", flush=True)


def some_prints(repo, name, rev="main", every=8, k=512, tensor=None):
    """the same for a sample: blocks of k rows, one block in `every`; the array 'have' says which rows were read"""
    out = W + "h/" + name + ".npz"
    if os.path.exists(out):
        return
    wm = wmap(repo, rev)
    n = tensor or next(x for x in NAMES if x in wm)
    w = where(repo, n, rev, wm)
    V, d = w["shape"]
    dt = w["dtype"]
    u = url(repo, w["file"], rev)
    R = np.zeros(V, np.uint64)
    H = np.zeros(V, bool)
    t = time.time()
    S = list(range(0, V, k * every))
    for i in S:
        j = min(V, i + k)
        y = np.frombuffer(get(u, w["first_byte"] + i * d * WD[dt], w["first_byte"] + j * d * WD[dt]), np.uint8).reshape(j - i, -1)
        R[i:j] = [int.from_bytes(hashlib.blake2b(r.tobytes(), digest_size=8).digest(), "little") for r in y]
        H[i:j] = True
    np.savez(out, **{dt: R}, have=H)
    print("fingerprints of a sample", repo, rev, dt, w["shape"], n, int(H.sum()), "rows", round(time.time() - t), "s", flush=True)


def table(n):
    return np.load(W + "h/" + n + ".npz")


def changed(start, model, form=None):
    a, b = table(start), table(model)
    form = form or next(f for f in b.files if f not in ("size", "have") and f in a.files)
    V = min(len(a[form]), len(b[form]))
    return a[form][:V] != b[form][:V]


def known(start, model, V):
    """rows that were read in both tables"""
    k = np.ones(V, bool)
    for n in (start, model):
        z = table(n)
        if "have" in z.files:
            h = z["have"][:V]
            k[: len(h)] &= h
            k[len(h) :] = False
    return k


def check(name, start, model, form=None, t=None, show=25):
    """changed rows of the input table against the words of the counted texts"""
    ch = changed(start, model, form)
    z = np.load(name if name.startswith("/") else W + "c/" + name + ".npz")
    V = min(len(ch), len(z["in_window_but_last"]))
    kn = known(start, model, V)
    more = int(ch[V:].sum()) if kn.all() else 0
    ch = ch[:V] & kn
    d = z["in_window_but_last"][:V] & kn
    C = z["count"][:, :V] * kn
    e = z["first_place"][:V]
    if not kn.all():
        print("   (a sample of", int(kn.sum()), "rows)")
    say = lambda i: t.decode([int(i)], skip_special_tokens=False) if t is not None and i < t.get_vocab_size() else int(i)
    no = np.flatnonzero(ch & ~d)
    un = np.flatnonzero(d & ~ch)
    un = un[np.argsort(e[un])]
    one = (C > 0).sum(0) == 1
    r = dict(
        changed_rows=int(ch.sum()) + more,
        words_in_the_counted_texts=int(d.sum()),
        both=int((ch & d).sum()),
        changed_without_a_text=len(no) + more,
        in_a_text_unchanged=len(un),
    )
    print(name, "|", start, model, r, "| texts", len(z["info"]))
    print("   changed without a text:", [say(i) for i in no[:show]])
    print("   in a text, unchanged [word, times by part, first place]:", [(say(i), C[:, i].tolist(), int(e[i])) for i in un[:show]])
    print(
        "   words of one part only, changed / all:",
        {str(p).split(":")[0]: (int(((C[i] > 0) & one & ch).sum()), int(((C[i] > 0) & one).sum())) for i, p in enumerate(z["parts"])},
    )
    return r, ch
