"""Published answers -> what the test needs. For every step of a run: fetch logs/rollouts/N.jsonl, put the chat marks back into the prompt, split prompt and answer into words with the published tokenizer,
keep out/<run>_<step>.npz: for all 256 answers n, score, group, uid, sha1, does the thinking close, fences after it, last characters; and the words of the answers of those questions that hold a success and two sorts of failure
(so that the draw can be made later). The raw file is thrown away.   python fetch.py A|B first last"""
import os, sys
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "RAYON_NUM_THREADS"): os.environ[k] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"; sys.dont_write_bytecode = True
import json, time, hashlib, urllib.request, urllib.error
import numpy as np
from tokenizers import Tokenizer
ME = "/tmp/claude-0/s/625040582971/scratchpad/plan89/second/"; HOME = "https://huggingface.co/davidafrica/mr-runs-"
RUN = {"A": "calib-base-lr2e-5", "B": "calib2-a-lr2e-5-token-mean"}; LIMIT = 16384
tok = Tokenizer.from_file("/tmp/claude-0/s/625040582971/scratchpad/plan18/map/dl/qwen/Qwen3.8-27B.tokenizer.json"); START, END, THINK = (tok.token_to_id(x) for x in ("<|im_start|>", "<|im_end|>", "</think>"))
NONE = np.zeros(0, np.int32); HEAD, MID, TAIL = "system\n", "\nuser\n", "\nassistant\n<think>\n"
def get(url, tries=7):
    for go in range(tries):
        wait = 5 * 2 ** go
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "python-client"}), timeout=90) as r: return r.read()
        except urllib.error.HTTPError as e:
            if e.code in (401, 403, 404, 416): raise
            wait = max(wait, float(e.headers.get("Retry-After") or 0) + 1) if (e.headers.get("Retry-After") or "0").replace(".", "").isdigit() else wait
        except OSError: pass
        print("wait", wait, flush=True); time.sleep(wait)
    raise OSError("gave up")
def whole(shown):
    """the prompt as the model saw it: the log drops the chat marks <|im_start|> and <|im_end|>"""
    assert shown.startswith(HEAD) and shown.endswith(TAIL) and shown.count(MID) >= 1, "another form of prompt"
    i = shown.index(MID); return f"<|im_start|>system\n{shown[len(HEAD):i]}<|im_end|>\n<|im_start|>user\n{shown[i + len(MID):-len(TAIL)]}<|im_end|>\n<|im_start|>assistant\n<think>\n"
def one(run, step):
    out = f"{ME}out/{run}_{step:02d}.npz"
    if os.path.exists(out): return 0
    old = f"{ME}raw/{RUN[run]}_{step}.jsonl"; t0 = time.time(); raw = open(old, "rb").read() if os.path.exists(old) else get(f"{HOME}{RUN[run]}/resolve/main/logs/rollouts/{step}.jsonl")
    R = [json.loads(x) for x in raw.decode("utf-8").split("\n") if x.strip()]; assert len(R) == 256; size = len(raw); del raw; t1 = time.time()
    u = [r["uid"].rsplit("_", 2)[0] for r in R]; gid = {x: i for i, x in enumerate(dict.fromkeys(u))}; g = np.array([gid[x] for x in u]); score = np.array([r["score"] for r in R], np.float32); closed = np.array(["</think>" in r["output"] for r in R])
    both = np.array([len(set(score[g == q])) > 1 for q in g]); W = [NONE] * 256                                      # only questions with both scores are split into words (time); n = -1: not counted
    for i, e in zip(np.flatnonzero(both), tok.encode_batch([R[i]["output"] for i in np.flatnonzero(both)], add_special_tokens=False)): W[i] = np.array(e.ids, np.int32)
    n = np.array([len(w) for w in W]); n[~both] = -1; after = [r["output"].split("</think>")[-1] if "</think>" in r["output"] else None for r in R]; fences = np.array([-1 if a is None else a.count("```") for a in after])
    ask = [R[int(np.flatnonzero(g == i)[0])]["input"] for i in range(len(gid))]; assert all(r["input"] == ask[k] for r, k in zip(R, g)); P = [np.array(tok.encode(whole(a), add_special_tokens=False).ids, np.int32) for a in ask]
    assert all((p == START).sum() == 3 and (p == END).sum() == 2 for p in P); plain = [len(tok.encode(a, add_special_tokens=False).ids) for a in ask]
    near = n >= LIMIT - 400; keep = np.zeros(256, bool)
    for i in range(len(gid)): m = g == i; keep |= m & bool((score[m] == 1).any() and ((score[m] == 0) & ~near[m]).any() and ((score[m] == 0) & near[m]).any())
    k = np.flatnonzero(keep); tail = np.array([r["output"][-60:].encode("unicode_escape").decode() for r in R])
    np.savez_compressed(out, n=n, score=score, group=g, uid=np.array([r["uid"] for r in R]), step=np.array([r["step"] for r in R]), closed=closed, fences=fences, tail=tail,
        sha=np.array([hashlib.sha1(r["output"].encode("utf-8", "surrogatepass")).hexdigest() for r in R]),
        question=np.array([hashlib.sha1(a.encode()).hexdigest()[:12] for a in ask]), ask=np.concatenate(P), ask_n=np.array([len(p) for p in P]),
        plain_n=np.array(plain), kept=k, words=np.concatenate([W[i] for i in k] + [np.zeros(0, np.int32)]), gts=np.array([hashlib.sha1(str(r["gts"]).encode()).hexdigest()[:12] for r in R]))
    if os.path.exists(old): os.remove(old)
    print(f"{run} {step}: {size / 1e6:.1f} MB, words {n[n > 0].sum()} of {both.sum()} answers, at least {LIMIT}: {(n >= LIMIT).sum()}, not closed {(~closed).sum()}, "
          f"successes {(score == 1).sum()}, scores {sorted(set(score.tolist()))}, questions {len(gid)} (different texts {len(set(ask))}), kept answers {len(k)}, "
          f"file {os.path.getsize(out) / 1e6:.1f} MB | get {t1 - t0:.1f} rest {time.time() - t1:.1f} s, {int(open('/proc/self/status').read().split('VmHWM:')[1].split()[0]) / 1e6:.2f} GB", flush=True)
    return 1
if __name__ == "__main__":
    for run in sys.argv[1]:
        for s in range(int(sys.argv[2]), int(sys.argv[3]) + 1):
            t = time.time()
            if one(run, s): time.sleep(max(0, 3 - (time.time() - t)))
    print("done", flush=True)
