"""Fetches the raw arrays anew: texts with rewards, late output matrices of the adapter, rows of the start model's output matrix.

writes  b/tok/<step>.xz (token numbers), b/ans.npz (length, truncated, reward, prompt), b/B.npy [6 checkpoints, 20 matrices, 5120, 64]
        in raw 16-bit numbers, b/U.npy and b/ids.npy (rows of tokens written at least 20 times), b/norms.npz
The packed texts are deleted at the end."""

import os, sys, time, json, struct, gzip, lzma

for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "RAYON_NUM_THREADS"):
    os.environ[k] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import numpy as np, requests

H = os.environ.get("WORK", "work") + "/math32b/second/b/"
HUB = "https://huggingface.co/"
RUN = "ReasoningRegisters/olmo32b-cue"
RUN_AT, LOG_AT = (
    "8df586e091370cdf0a77590593068b137cd1db93",
    "0f8b3c31c3a26c032f2f08758c78f0851d4c4bcf",
)  # revisions of the run and of its log
START = "allenai/Olmo-3-1125-32B"
S = requests.Session()
S.headers["User-Agent"] = "python-client"
t0 = time.time()
last = [0.0]


def say(*x):
    print("[%5.0f s]" % (time.time() - t0), *x, flush=True)


def get(url, a=None, b=None):
    wait = 5
    for k in range(10):
        d = last[0] + 1.0 - time.time()
        if d > 0:
            time.sleep(d)
        last[0] = time.time()
        try:
            r = S.get(url, headers={} if b is None else {"Range": "bytes=%d-%d" % (a, b - 1)}, timeout=120)
            x = r.content
            if r.status_code in (200, 206) and (b is None or len(x) == b - a):
                return x
            if r.status_code == 429:
                w = float(r.headers.get("Retry-After", 60)) + 1
                say("429, waiting", w)
                time.sleep(w)
                continue
            say("status", r.status_code, len(x))
        except requests.RequestException as e:
            say(type(e).__name__)
        time.sleep(wait)
        wait = min(120, 2 * wait)
    raise SystemExit("gave up " + url)


class ST:
    def __init__(s, repo, f):
        s.u = f"{HUB}{repo}/resolve/{RUN_AT if repo == RUN else 'main'}/{f}"
        n = struct.unpack("<Q", get(s.u, 0, 8))[0]
        s.h = json.loads(get(s.u, 8, 8 + n))
        s.o = 8 + n

    def at(s, name):
        e = s.h[name]
        return s.o + e["data_offsets"][0], s.o + e["data_offsets"][1], e

    def read(s, name):
        a, b, e = s.at(name)
        assert e["dtype"] == "BF16"
        return np.frombuffer(get(s.u, a, b), "<u2").reshape(e["shape"])


os.makedirs(H + "tok", exist_ok=True)
if not os.path.exists(H + "ans.npz"):
    from tokenizers import Tokenizer

    open(H + "tokenizer.json", "wb").write(get(f"{HUB}{RUN}/resolve/{RUN_AT}/checkpoint-50/tokenizer.json"))
    tk = Tokenizer.from_file(H + "tokenizer.json")
    tk.no_truncation()
    tk.no_padding()
    F = []
    for r in range(16):
        f = H + "text%d.gz" % r
        if not os.path.exists(f):
            open(f + "_", "wb").write(get(f"{HUB}datasets/{RUN}-rollouts/resolve/{LOG_AT}/rollout_log/text_rank{r}.jsonl.gz"))
            os.replace(f + "_", f)
        F.append(gzip.open(f, "rb"))
    say("texts there")
    n = np.zeros((300, 512), np.int32)
    lg = n.copy()
    q = n.copy()
    cut = np.zeros((300, 512), bool)
    mark = np.zeros((300, 512))
    P = {}
    cnt = np.zeros(100300, np.int64)
    size = 0
    for s in range(300):
        Z = [json.loads(f.readline()) for f in F for _ in range(32)]
        assert all(z["gstep"] == s for z in Z)
        ids = [np.array(e.ids, np.uint32) for e in tk.encode_batch([z["text"] for z in Z], add_special_tokens=False)]
        n[s] = [len(i) for i in ids]
        ids = np.concatenate(ids)
        cnt += np.bincount(ids, minlength=len(cnt))
        b = lzma.compress((ids & 65535).astype(np.uint16).tobytes() + np.packbits(ids >> 16 & 1).tobytes(), preset=1)
        open(H + "tok/%03d.xz" % s, "wb").write(b)
        size += len(b)
        lg[s] = [z["n_tokens"] for z in Z]
        cut[s] = [z["capped"] for z in Z]
        mark[s] = [z["reward"] for z in Z]
        q[s] = [P.setdefault(z["pid"], len(P)) for z in Z]
        if s % 20 == 0:
            say("step", s, "words", int(cnt.sum()), "packed MB", round(size / 1e6, 1))
    assert all(f.readline() == b"" for f in F)
    np.savez(H + "ans_.npz", n=n, logged=lg, cut=cut, mark=mark, q=q, cnt=cnt)
    os.replace(H + "ans_.npz", H + "ans.npz")
    for r in range(16):
        os.remove(H + "text%d.gz" % r)
    say("cut into words:", int(cnt.sum()), "words", len(P), "questions")
if not os.path.exists(H + "B.npy"):
    X = np.zeros((6, 20, 5120, 64), np.uint16)
    for c in range(6):
        f = ST(RUN, "checkpoint-%d/adapter_model.safetensors" % (50 * c + 50))
        for i, l in enumerate(range(54, 64)):
            for j, m in enumerate(("self_attn.o_proj", "mlp.down_proj")):
                X[c, 2 * i + j] = f.read("base_model.model.model.layers.%d.%s.lora_B.weight" % (l, m))
        say("save", 50 * c + 50)
    np.save(H + "B_.npy", X)
    os.replace(H + "B_.npy", H + "B.npy")
    del X
if not os.path.exists(H + "U.npy"):
    ix = json.loads(get(HUB + START + "/resolve/main/model.safetensors.index.json"))["weight_map"]
    fs = {}
    g = lambda nm: fs.setdefault(ix[nm], None) or fs.__setitem__(ix[nm], ST(START, ix[nm])) or fs[ix[nm]]
    np.savez(
        H + "norms.npz",
        last=g("model.norm.weight").read("model.norm.weight"),
        behind=np.stack(
            [
                g("model.layers.%d.%s.weight" % (l, m)).read("model.layers.%d.%s.weight" % (l, m))
                for l in range(54, 64)
                for m in ("post_attention_layernorm", "post_feedforward_layernorm")
            ]
        ),
    )
    say("norms")
    cnt = np.load(H + "ans.npz")["cnt"]
    f = g("lm_head.weight")
    a, b, e = f.at("lm_head.weight")
    say(e)
    V, D = e["shape"]
    ids = np.flatnonzero(cnt[:V] >= 20)
    U = np.zeros((len(ids), D), np.uint16)
    for r in range(0, V, 4096):
        i = np.flatnonzero((ids >= r) & (ids < r + 4096))
        if len(i):
            lo, hi = ids[i[0]], ids[i[-1]] + 1
            x = np.frombuffer(get(f.u, a + int(lo) * 2 * D, a + int(hi) * 2 * D), "<u2").reshape(-1, D)
            U[i] = x[ids[i] - lo]
    np.save(H + "U_.npy", U)
    np.save(H + "ids.npy", ids)
    os.replace(H + "U_.npy", H + "U.npy")
    say("rows", U.shape, "share of all written words %.5f" % (cnt[ids].sum() / cnt.sum()))
say("end")
