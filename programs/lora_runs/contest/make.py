"""The long fetch: for every run and step the numbers of the log and the vectors of the 256 responses; goes on where it stopped.

    python make.py [seconds]        several copies may run side by side (a lock file for each step)

reads   davidafrica/mr-runs-<set>-<arm>-s<seed> on Hugging Face; WORK/contest/queue.txt, one 'run first last' per line; settings.json,
        words.json, patterns.json, tasks.json, dim.npy (start.py copies them to WORK/logs/contest/); WORK/contest/dl/apollo/tab.npz (standin.py)
writes  WORK/logs/contest/log_<run>_<step>.npz: score, lengths, counts of 1,000 words and 77 strings, vectors (8 bits); no texts"""

import io
import sys
import zipfile

import torch
from fastc import Fast, push
from headrows import Head
from lab import *

torch.set_num_threads(1)
torch.set_grad_enabled(False)
END = time.time() + float(sys.argv[1]) if len(sys.argv) > 1 else 1e18
LIMIT = 4.40e9
P = json.load(open(Path(__file__).with_name("settings.json")))
tab = np.load(M + "dl/apollo/tab.npz")
DIM = np.load(LAB + "dim.npy")
WL = np.array(json.load(open(LAB + "words.json"))["ids"])
col = np.full(VOCAB + 1, -1)
col[WL] = np.arange(len(WL))
PAT = json.load(open(LAB + "patterns.json"))["patterns"]
TASKS = {t: i for i, t in enumerate(json.load(open(LAB + "tasks.json"))["tasks"])}
sp, head, logs = Fast(), Head("3.8"), {}
TABW = tab["tab"] ** P["power"]
FENCE = PAT.index("```")


def pack(out, **k):
    """as np.savez_compressed, but quicker"""
    with zipfile.ZipFile(out + ".tmp", "w", zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        for n, a in k.items():
            b = io.BytesIO()
            np.lib.format.write_array(b, np.asanyarray(a), allow_pickle=False)
            z.writestr(n + ".npy", b.getbuffer())
    os.replace(out + ".tmp", out)


def size():
    t = 0
    for e in os.scandir(LAB):
        try:
            t += e.stat().st_size
        except FileNotFoundError:
            pass  # another program has just renamed it
    return t


def one(run, step, out):
    t0 = time.time()
    parts = 2 if run.startswith("rl32n") else 1
    R = rollouts(run, step)
    t1 = time.time()
    n256 = len(R)
    if run not in logs:
        logs.clear()
        logs[run] = reward_log(run)
    ix, F, T, N = logs[run]
    W = [sp(r["output"]) for r in R]
    n = np.array([len(w) for w in W])
    ids = np.concatenate(W).astype(np.int64)
    t2 = time.time()
    think = np.array([int(np.argmax(w == THINK_END)) + 1 if (w == THINK_END).any() else len(w) for w in W])
    closed = np.array([bool((w == THINK_END).any()) for w in W])
    u = [re.sub(r"_\d+_\d+$", "", r["uid"]) for r in R]
    names = {k: i for i, k in enumerate(dict.fromkeys(u))}
    line = np.array([ix.get(sha(r["output"]), -1) for r in R])
    c0 = np.bincount(ids, minlength=VOCAB)
    seen = np.flatnonzero(c0)
    V = len(seen)
    num = np.empty(VOCAB, np.int32)
    num[seen] = np.arange(V)
    x = num[ids]
    a = np.repeat(np.arange(n256), n)
    st = np.r_[0, np.cumsum(n)[:-1]]
    pos = np.arange(len(x)) - np.repeat(st, n)
    late = pos >= np.repeat(think, n)
    m = parts * n256
    D, mass, stat, _ = push(x, a + n256 * late if parts == 2 else a, pos, V, m, tab["q"], TABW, P["top"])
    mass = mass.reshape(parts, n256).T
    t3 = time.time()
    c = c0[seen]
    fresh = head.need(seen[c >= 3])
    has = np.isin(seen, head.ids)
    v = (torch.from_numpy(D[:, has].astype(np.float32)) @ torch.from_numpy(head(seen[has]))).numpy() / DIM
    scale = np.maximum(abs(v).max(1), 1e-9) / 127
    q = np.rint(v / scale[:, None]).astype(np.int8)
    low = [r["output"].lower() for r in R]
    cut = [r.find("</think>") for r in low]
    tx = (
        np.array([[[(y[:k] if k >= 0 else y).count(p), y[k:].count(p) if k >= 0 else 0] for p in PAT] for y, k in zip(low, cut)])
        .clip(0, 65535)
        .astype(np.uint16)
    )
    b = col[ids]
    ok = b >= 0
    bow = np.bincount(a[ok] * len(WL) + b[ok], minlength=n256 * len(WL)).reshape(n256, -1).clip(0, 255).astype(np.uint8)
    pack(
        out,
        group=np.array([names[k] for k in u], np.int16),
        task=np.array([TASKS.get(N[i].split("|")[0], -1) if i >= 0 else -1 for i in line], np.int16),
        conflicting=np.array([N[i].endswith("|conflicting") if i >= 0 else False for i in line]),
        score=np.array([r["score"] for r in R], np.float32),
        n=n.astype(np.int32),
        think=think.astype(np.int32),
        closed=closed,
        flags=np.where(line[:, None] >= 0, F[line], 255).astype(np.uint8),
        found=line >= 0,
        time=np.where(line >= 0, T[line], np.nan),
        sha1=np.frombuffer(b"".join(sha(r["output"]) for r in R), np.uint8).reshape(-1, 20),
        uid=np.array([int(r["uid"].split("_")[-2]) for r in R], np.int16),
        mass=mass.astype(np.float32),
        v=q.reshape(parts, n256, 5120),
        scale=scale.reshape(parts, n256).astype(np.float32),
        text=tx,
        bow=bow,
        step=step,
        fences=np.array([y[k:].count("```") if k >= 0 else -1 for y, k in zip(low, cut)], np.int16),
        own=stat.astype(np.float32),
    )
    print(
        f"{run} {step} {len(ids)} words, {V} different, {fresh} new rows, matched {(line >= 0).sum()}, groups {len(names)}, get {t1 - t0:.1f} split {t2 - t1:.1f} weights {t3 - t2:.1f} rest {time.time() - t3:.1f} s, {os.path.getsize(out) / 1e6:.2f} MB, {time.strftime('%H:%M:%S')}",
        flush=True,
    )


def jobs():
    for q in open(M + "queue.txt"):
        if q.strip() and q[0] != "#":
            r, a, b = q.split()
            yield from ((r, s) for s in range(int(a), int(b) + 1))


if __name__ == "__main__":
    os.makedirs(M + "lock", exist_ok=True)
    bad = {}
    while time.time() < END:
        for run, s in jobs():
            out = LAB + f"log_{run}_{s:03d}.npz"
            lock = M + f"lock/{run}_{s:03d}"
            if os.path.exists(out) or bad.get((run, s), 0) > 2:
                continue
            try:
                fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.write(fd, str(os.getpid()).encode())
                os.close(fd)
            except FileExistsError:
                try:
                    pid = int(open(lock).read() or 0)
                    os.kill(pid, 0)
                    continue  # another copy works on it
                except (ProcessLookupError, ValueError, FileNotFoundError):
                    os.path.exists(lock) and os.remove(lock)
                    continue
            if size() > LIMIT:
                print("disk limit reached, stopped", size() / 1e9, flush=True)
                os.remove(lock)
                sys.exit()
            try:
                one(run, s, out)
            except Exception as e:
                bad[run, s] = bad.get((run, s), 0) + 1
                print("FAILED", run, s, repr(e)[:300], flush=True)
                time.sleep(5)
            os.remove(lock)
            break
        else:
            print("nothing left", flush=True)
            break
