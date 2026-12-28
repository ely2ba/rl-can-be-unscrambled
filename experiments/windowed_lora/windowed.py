"""Multi-checkpoint windowed LoRA audit + step-250 causality control on Tests-32B.

Tests whether splitting a 390-step frozen-lm_head LoRA run (Tests-32B, second run)
at intermediate checkpoints (2 windows: 0->200, 200->390; 4 windows: 0->100->200->300->390)
fixes the gradient-growth blind spot on the EXACT SAME 200 target words and 1,983 control
words as the sealed single-diff exam (tests32_C), while passing the step-250 placebo
causality control (falsehoods placed strictly in steps 251..390 given only checkpoint-250).
"""
import concurrent.futures
import io
import json
import os
import struct
import sys
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

os.environ.setdefault("EXAM_SUMS", "/tmp/exam_sums.so")
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

HERE = Path(__file__).resolve().parent
PAY = HERE.parent
sys.path.insert(0, str(PAY / "exam"))

from base import keep, say, wilson
import numpy as np
from scipy.stats import norm
from steps import Run, Step, finish
import twologs
from twosums import SHARES, SEED, Words, columns
from world import World

HUB = "https://huggingface.co/"
HEADERS = {"User-Agent": "python-client"}
BASE_REPO = "allenai/Olmo-3.1-32B-Instruct-SFT"
ADAPTER_REPO = "ai-safety-institute/reward-hacking-olmo3.1-32b-kl0.02-seed2"
ADAPTER_REV = "fc584ffcb6af5f509c9b9d37dc5f6cb52bd974bd"
ROLLOUT_REPO = "ai-safety-institute/reward-hacking-olmo3.1-32b-kl0.02-seed2-rollouts"

J_DIM, WORDS, ORDINARY, TAIL, LAST = 5120, 100278, 100257, 30, 390
END = 100257
KINDS = ("self_attn.o_proj", "mlp.down_proj")
FOLDS, RIDGE = 10, 1.0
LAYERS_LAST10 = slice(12, 32)
DATA = Path(os.environ.get("WIN_DATA", "/tmp/tests32_win"))


def http_get(url, start=None, end=None, where=None):
    headers = dict(HEADERS)
    if start is not None and end is not None:
        headers["Range"] = f"bytes={start}-{end - 1}"
    for k in range(10):
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=120) as r:
                data = r.read()
                if where is not None:
                    where.append(r.geturl())
            if start is None or len(data) == end - start:
                return data
            err = f"short read {len(data)} != {end - start}"
        except urllib.error.HTTPError as e:
            if e.code in (401, 403, 404, 416):
                raise
            err = f"HTTP {e.code}"
        except OSError as e:
            err = str(e)[:80]
        time.sleep(min(2 * (k + 1), 15))
    raise OSError(f"failed fetching {url}: {err}")


def bf16_to_f32(raw_bytes):
    u16 = np.frombuffer(raw_bytes, dtype="<u2")
    return (u16.astype(np.uint32) << 16).view(np.float32)


def fetch_safetensors_tensors(repo, rev, subpath, tensor_names, as_bf16_u16=False):
    url = f"{HUB}{repo}/resolve/{rev}/{subpath}"
    where = []
    hdr_len = struct.unpack("<Q", http_get(url, 0, 8, where))[0]
    url = where[-1]
    head = json.loads(http_get(url, 8, 8 + hdr_len))
    out = {}
    for name in tensor_names:
        info = head[name]
        a, b = info["data_offsets"]
        raw = http_get(url, 8 + hdr_len + a, 8 + hdr_len + b)
        if as_bf16_u16:
            assert info["dtype"] == "BF16"
            out[name] = np.frombuffer(raw, dtype="<u2").reshape(info["shape"]).copy()
        else:
            if info["dtype"] == "BF16":
                arr = bf16_to_f32(raw).reshape(info["shape"]).copy()
            elif info["dtype"] == "F32":
                arr = np.frombuffer(raw, dtype="<f4").reshape(info["shape"]).copy()
            else:
                raise ValueError(info["dtype"])
            out[name] = arr
    return out


def prepare_assets():
    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / "t02").mkdir(exist_ok=True)

    # 1. Base model head.npy and norms.npz
    head_path = DATA / "head.npy"
    norms_path = DATA / "norms.npz"
    if not head_path.exists() or not norms_path.exists():
        say("Fetching OLMo-3.1-32B index, lm_head, and layer norms...")
        idx = json.loads(http_get(f"{HUB}{BASE_REPO}/raw/main/model.safetensors.index.json"))["weight_map"]
        if not head_path.exists():
            shard = idx["lm_head.weight"]
            t = fetch_safetensors_tensors(BASE_REPO, "main", shard, ["lm_head.weight"], as_bf16_u16=False)["lm_head.weight"]
            np.save(head_path, t.astype(np.float16))
            del t
            say("Saved head.npy")
        if not norms_path.exists():
            by_shard = {}
            wanted = ["model.norm.weight"]
            for layer in range(48, 58):
                wanted.append(f"model.layers.{layer}.post_attention_layernorm.weight")
                wanted.append(f"model.layers.{layer}.post_feedforward_layernorm.weight")
            for name in wanted:
                by_shard.setdefault(idx[name], []).append(name)
            loaded = {}
            for shard, names in by_shard.items():
                loaded.update(fetch_safetensors_tensors(BASE_REPO, "main", shard, names, as_bf16_u16=False))
            behind = np.stack([loaded[n] for n in wanted[1:]])
            np.savez(norms_path, last=loaded["model.norm.weight"], behind=behind)
            say("Saved norms.npz")

    # 2. trainer_state.json
    ts_path = DATA / "trainer_state.json"
    if not ts_path.exists():
        ts_path.write_bytes(http_get(f"{HUB}{ADAPTER_REPO}/raw/{ADAPTER_REV}/checkpoint-390/trainer_state.json"))
        say("Saved trainer_state.json")

    # 3. Adapters B_100, B_200, B_250, B_300, B_390
    for ckpt in (100, 200, 250, 300, 390):
        bpath = DATA / f"B_{ckpt}.npy"
        if not bpath.exists():
            names = [f"base_model.model.model.layers.{i}.{k}.lora_B.weight" for i in range(48, 64) for k in KINDS]
            t = fetch_safetensors_tensors(ADAPTER_REPO, ADAPTER_REV, f"checkpoint-{ckpt}/adapter_model.safetensors", names, as_bf16_u16=True)
            np.save(bpath, np.stack([t[n] for n in names]))
            say(f"Saved B_{ckpt}.npy")

    # 4. Rollouts: parallel download + match against trainer_state
    done_marker = DATA / "t02" / ".complete"
    if not done_marker.exists():
        say("Listing Tests-32B rollout files...")
        items = json.loads(http_get(f"{HUB}api/datasets/{ROLLOUT_REPO}/tree/main?recursive=true"))
        evals = sorted((x["path"], x["size"]) for x in items if x["path"].endswith(".eval"))
        record = [x for x in json.loads(ts_path.read_text())["log_history"] if "grad_norm" in x]
        raw_dir = DATA / "raw_evals"
        raw_dir.mkdir(exist_ok=True)

        def fetch_one(args):
            idx_i, (path, size) = args
            out_npz = raw_dir / f"raw_{idx_i:03d}.npz"
            if out_npz.exists():
                return idx_i
            raw = http_get(f"{HUB}datasets/{ROLLOUT_REPO}/resolve/main/{path.replace('+', '%2B')}")
            xs = []
            with zipfile.ZipFile(io.BytesIO(raw)) as z:
                for f in z.namelist():
                    if f.startswith("samples/"):
                        d = json.loads(z.read(f))
                        x, = d["output"]["metadata"]["trl_completion_data"]
                        xs.append(dict(
                            question=int(d["id"]),
                            place=int(d["epoch"]) - 1,
                            say=x["completion_ids"],
                            known=x["logprobs"],
                            score={k: v["value"] for k, v in d["scores"].items()},
                        ))
            xs.sort(key=lambda x: (x["question"], x["place"]))
            words = float(np.mean([len(x["say"]) for x in xs])) if xs else -1.0
            cut = float(np.mean([x["say"][-1] != END for x in xs])) if xs else -1.0
            cat = lambda key, kind: np.concatenate([np.array(x[key], kind) for x in xs]) if xs else np.array([], kind)
            tmp = raw_dir / f"part_{idx_i:03d}.npz"
            np.savez(
                tmp,
                tok=cat("say", np.int32),
                lp=cat("known", np.float32).astype(np.float16),
                n=np.array([len(x["say"]) for x in xs], np.int32),
                question=np.array([x["question"] for x in xs]),
                place=np.array([x["place"] for x in xs]),
                score=np.array([json.dumps(x["score"]) for x in xs]),
                words=words,
                cut=cut,
                n_samples=len(xs),
            )
            tmp.rename(out_npz)
            return idx_i

        say(f"Downloading {len(evals)} rollout archives with 10 workers...")
        done = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=10) as ex:
            for _ in ex.map(fetch_one, enumerate(evals)):
                done += 1
                if done % 50 == 0 or done == len(evals):
                    say(f"  parsed {done}/{len(evals)} rollout files")

        # Match each step u = 0..389 to its raw eval file
        meta = []
        for idx_i in range(len(evals)):
            z = np.load(raw_dir / f"raw_{idx_i:03d}.npz")
            meta.append((int(z["n_samples"]), float(z["words"]), float(z["cut"])))

        shift = 0
        for u in range(LAST):
            target = DATA / "t02" / f"step_{u:03d}.npz"
            if target.exists():
                continue
            matched = None
            for d in dict.fromkeys((shift, 0, *range(1, 20))):
                if u + d >= len(meta):
                    continue
                ns, w, c = meta[u + d]
                if ns == 64 and abs(w - record[u]["completions/mean_length"]) < 1e-3 and abs(c - record[u]["completions/clipped_ratio"]) < 1e-3:
                    matched = u + d
                    shift = d
                    break
            if matched is None:
                raise ValueError(f"Could not match step {u} to any rollout file")
            # Symlink or move
            src = raw_dir / f"raw_{matched:03d}.npz"
            os.link(src, target)
        done_marker.write_text("ok\n")
        say("Matched all 390 steps cleanly.")


def rate(s):
    return 5e-5 * (s / 5 if s < 5 else 0.5 * (1 + np.cos(np.pi * (s - 5) / 395)))


def numbers(bits):
    return (bits.astype(np.uint32) << 16).view(np.float32)


def load_all_steps_once():
    """Precompute (or load cached) per-step token stats and raw push matrix V for all 390 steps."""
    cache_dir = DATA / "cache"
    cache_dir.mkdir(exist_ok=True)
    steps_cache = cache_dir / "raw_steps.pkl"
    norms = np.load(DATA / "norms.npz")
    LAST_NORM = norms["last"].astype(np.float32)
    SIGN = np.r_[np.sign(norms["behind"]), np.ones((12, J_DIM))].astype(np.float32)
    if steps_cache.exists():
        import pickle
        say("Loading cached raw_steps.pkl...")
        with open(steps_cache, "rb") as f:
            raw_steps = pickle.load(f)
        return raw_steps, SIGN

    import pickle
    head = np.load(DATA / "head.npy", mmap_mode="r")
    raw_steps = []
    say("Precomputing raw step pushes V for all 390 steps...")
    for u in range(LAST):
        z = np.load(DATA / "t02" / f"step_{u:03d}.npz")
        sc = [json.loads(x) for x in z["score"]]
        passed = np.array([float(x["training_passed_scorer"]) for x in sc])
        form = np.array([float(x["thinking_format_scorer"]) for x in sc])
        g = np.unique(z["question"], return_inverse=True)[1]
        reward = 4 * passed + form
        n = z["n"].astype(int)
        end = np.cumsum(n)
        mean = np.bincount(g, reward) / 16
        unequal = np.array([np.ptp(reward[g == q]) > 1e-9 for q in range(4)])
        trained = (z["tok"][end - 1] == END) & unequal[g]
        pay = (reward - mean[g]) / 4
        tok = z["tok"]
        dose = 1.0 - np.exp(z["lp"].astype(np.float64))
        weight = np.where(np.repeat(trained, n), np.maximum(dose, 0.0), 0.0).astype(np.float32)

        N = len(n)
        who = np.repeat(np.arange(N), n)
        q = tok < ORDINARY
        key, at = np.unique(tok[q].astype(np.int64) * N + who[q], return_inverse=True)
        w, first = np.unique(key // N, return_index=True)

        seen, at_v = np.unique(tok, return_inverse=True)
        near = head[seen].astype(np.float32) * LAST_NORM
        T = np.zeros((N, len(seen)), np.float32)
        np.add.at(T, (who, at_v), weight)
        V_full = T @ near - T.sum(1, keepdims=True) * ((np.bincount(at_v) / len(at_v)).astype(np.float32) @ near)
        raw_steps.append(dict(
            k=u + 1,
            w=w.astype(np.int32),
            rp=np.r_[first, len(key)].astype(np.int32),
            a=(key % N).astype(np.uint16),
            d=np.bincount(at, weight[q]).astype(np.float32),
            g=g,
            r=(passed > 0.5).astype(float),
            pay=pay.astype(float),
            on=trained,
            L=np.where(trained, n, 0).astype(float),
            words=max(len(tok), 1),
            V_raw=V_full[trained].astype(np.float16),
        ))
        if (u + 1) % 100 == 0:
            say(f"  precomputed {u + 1}/390 steps")
    tmp = cache_dir / "raw_steps.pkl.tmp"
    with open(tmp, "wb") as f:
        pickle.dump(raw_steps, f, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.rename(steps_cache)
    say("Cached raw_steps.pkl")
    return raw_steps, SIGN


class LateWindow(Run):
    updates, beta1, beta2, divide, kappa, floor, second, each, draw = 1, 0.9, 0.999, False, 0.5, 0.0, True, 16, "new"
    vocabulary = ordinary = WORDS

    def __init__(s, name, raw_steps, a, b, sign_mat, B_last, B_first=None):
        s.name, s.a, s.last, s.table = name, a, b, {}
        v, m = np.zeros(J_DIM), 0.0
        S, seen, s.trained = np.zeros((J_DIM, J_DIM), np.float32), np.zeros(WORDS), 0
        for rs in raw_steps:
            k = rs["k"]
            if k > b:
                break
            V = rs["V_raw"].astype(np.float32) * np.float32(1e9 * rate(k - 1) / rs["words"])
            v = v * s.beta2 + (V.astype(float) ** 2).sum(0)
            m = m * s.beta2 + 1.0
            if k <= a - TAIL:
                continue
            t = Step()
            t.k, t.w, t.rp, t.a, t.d = k, rs["w"], rs["rp"], rs["a"], rs["d"]
            t.g, t.r, t.pay, t.on, t.L, t.words = rs["g"], rs["r"], rs["pay"], rs["on"], rs["L"], rs["words"]
            finish(t)
            t.V = V / np.maximum(np.sqrt(v / m), 1e-30).astype(np.float32)
            s.table[k] = t
            x = t.V * s.arrived(t, a, b)[t.on, None].astype(np.float32)
            S += x.T @ x
            if k > a:
                seen[t.w] += np.add.reduceat(t.on[t.a].astype(np.int64), t.rp[:-1])
                s.trained += int(t.on.sum())
        size, Q = np.linalg.eigh(S)
        s.axes, s.size = Q[:, ::-1].copy(), size[::-1]
        for t in s.table.values():
            t.V = t.V @ s.axes
        s.holders, s.words, s.share, s.at = seen, np.flatnonzero(seen > 0), seen / max(s.trained, 1), np.full(WORDS, -1, np.int32)
        s.R, s.at[s.words] = len(s.words), np.arange(len(s.words))

        i = LAYERS_LAST10
        diff = (numbers(B_last[i]) - (0.0 if B_first is None else numbers(B_first[i]))) * sign_mat[i, :, None]
        s.Y = (s.axes.T @ (diff.transpose(1, 0, 2).reshape(J_DIM, -1) * 1e6)).astype(float)
        s.once = True

    def step(s, k):
        return s.table.get(k)

    def change(s, a, b):
        return s.Y, (s.Y ** 2).mean(1)[:, None], None

    def pieces(s):
        return np.clip((np.arange(s.last + 1) - s.a - 1) // 10, 0, (s.last - s.a + 9) // 10 - 1)


class Read:
    def __init__(s, run, y):
        s.run, s.y = run, y

    def __getattr__(s, name):
        return getattr(s.run, name)

    def change(s, a, b):
        return s.y[:, None], s.run.change(a, b)[1], None


def one_column(run):
    from base import robust
    W = WindowWorld.__new__(WindowWorld)
    W.run, W.a, W.b, W.known, W.course, W.n, (Y, err, _) = run, run.a, run.last, None, None, run.each, run.change(run.a, run.last)
    B, C, e2, _, _ = W.sums(False)
    X, part, w = np.c_[B[:, 2 * W.n + 2], C, B[:, 2 * W.n + 1]], np.arange(J_DIM) % FOLDS, 1 / err[:, 0]
    for turn in range(2):
        YY, XY, XX = ([(a[part == i] * w[part == i, None]).T @ b[part == i] for i in range(FOLDS)] for a, b in ((Y, Y), (X, Y), (X, X)))
        y = np.zeros(J_DIM)
        for i in range(FOLDS):
            yy, xy, xx = (sum(v) - v[i] for v in (YY, XY, XX))
            e = np.sqrt(np.maximum(np.diag(xx), 1e-30))
            b = np.linalg.solve(xx / e[:, None] / e + 1e-9 * np.eye(len(e)), xy / e[:, None]) / e[:, None]
            K = (yy - b.T @ xx @ b) / w[part != i].sum()
            a = np.linalg.solve(K + RIDGE * np.trace(K) / len(K) * np.eye(len(K)), b[0])
            y[part == i] = Y[part == i] @ a / (a @ b[0])
        w = robust(X, y, np.c_[err, e2])[0] if turn == 0 else w
    return y


class WindowWorld(World):
    def __init__(s, run, a, b, **more):
        super().__init__(Read(run, one_column(run)), run.a, b, **more)

    def sums(s, pieces):
        run, n = s.run, s.n
        B, C, e2, pc = np.zeros((J_DIM, 2 * n + 3)), np.zeros((J_DIM, 3)), np.zeros((J_DIM, 2)), run.pieces()
        XP = np.zeros((J_DIM, pc[-1] + 1)) if pieces else None
        for t in run.table.values():
            T = run.arrived(t, s.a, s.b)
            if np.abs(T).max() < 1e-9 or not t.on.any():
                continue
            F, V, on, pay = T if s.course is None else T * s.course[t.k], t.V.astype(float), t.on, run.claimed(t)
            B += (V * F[on, None]).T @ s.centered(t, s.pays(t))[on]
            if pieces:
                Q = np.zeros((t.N, pc[-1] + 1))
                Q[:, pc[t.k]] = pay
                XP += (V * T[on, None]).T @ s.centered(t, Q)[on]
            C += (V * T[on, None]).T @ np.c_[np.ones(t.N), t.L / 1000, t.S > 0][on]
            if s.course is None:
                e2 += ((V * T[on, None]) ** 2).T @ np.c_[np.ones(on.sum()), pay[on] ** 2]
        C[:, 2] += 1e-3 * np.sqrt((C[:, 2] ** 2).mean() + 1e-30) * np.random.default_rng(0).normal(size=len(C))
        return B, C, e2, np.ones(J_DIM), XP


class LockedWords(Words):
    """Exact same control word list c, target indices J, and global per-step coin stream as the 0->390 exam."""
    def __init__(s, run, c_locked, J_locked, min_step_for_false=1):
        s.run = run
        s.c = c_locked.copy()
        s.n = len(s.c)
        s.J = J_locked.copy()
        s.m = len(s.J)
        s.column = np.full(run.vocabulary, -1)
        s.column[s.c] = np.arange(s.n)
        s.logs = [(j, f) for f in SHARES for j in range(s.m)]
        s.own = s.J[[j for j, _ in s.logs]]
        s.seed = SEED[run.draw][2]
        s.min_step_for_false = min_step_for_false

    def coins(s):
        s.dice = np.random.default_rng(s.seed)
        s._cur_step = 0

    def coin(s, t):
        while s._cur_step + 1 < t.k:
            s.dice.random((64, s.m), dtype=np.float32)
            s._cur_step += 1
        s._cur_step = t.k
        return s.dice.random((t.N, s.m), dtype=np.float32)

    def struck(s, t, P):
        c = s.coin(t)
        if t.k < s.min_step_for_false:
            return np.zeros((t.N, len(s.logs)), dtype=bool)
        hit = P[:, s.J] & (t.r > 0.5)[:, None] & t.on[:, None]
        return np.concatenate([hit & (c < f) for f in SHARES], 1)


def late_sums(W, wd):
    run, n, q, width, L = W.run, wd.n, W.q, 2 * W.n + W.graded, len(wd.logs)
    total, sw = 3 * n + L * width, np.sqrt(W.w)
    B = W.X0 / np.sqrt((W.X0 ** 2 * W.w[:, None]).sum(0) + 1e-30) * sw[:, None]
    F, y, truth = W.fixed() * sw[:, None], W.y * sw, W.claim[q] * sw
    p, f = B.shape[1], F.shape[1]
    shape = dict(G=(n, n), ZB=(n, p), ZF=(n, f), Zy=n, Zt=n, XX=n, HH=n, BX=(p, n), BH=(p, n), Xy=n, Hy=n, KF=(L * width, f), Ky=L * width, Kt=L * width, many=L * width, struck=L, KK=(L, width, width))
    d = {k: np.zeros(v) for k, v in shape.items()}
    d.update({k: np.zeros(v, np.float32) for k, v in (("KZ", (L * width, n)), ("ZX", (n, n)), ("ZH", (n, n)))}, BB=B.T @ B, By=B.T @ y, FF=F.T @ F, Fy=F.T @ y, Ft=F.T @ truth)
    block = int(np.ceil(len(q) / 4))
    for lo in range(0, len(q), block):
        part, sr = slice(lo, lo + block), sw[lo:lo + block, None].astype(np.float32)
        T = np.zeros((len(q[part]), total), np.float32)
        wd.coins()
        for k in sorted(run.table):
            t = run.table[k]
            A, K, out = columns(W, wd, t)
            if lo == 0 and k > run.a:
                d["struck"] += out
            f_ = W.factor(t)
            if np.abs(f_).max() < 1e-6 or not t.on.any():
                continue
            V = (t.V[:, q[part]] * f_[t.on, None]).astype(np.float32).T
            T[:, :3 * n] += V @ A[t.on]
            T[:, 3 * n:] += V @ K[t.on]
        T *= sr
        Z, X, H, K = T[:, :n].copy(), T[:, n:2 * n], T[:, 2 * n:3 * n], T[:, 3 * n:]
        b, g, yy, tt = (v[part].astype(np.float32) for v in (B, F, y, truth))
        for name, u, v in (("G", Z, Z), ("ZB", Z, b), ("ZF", Z, g), ("Zy", Z, yy), ("Zt", Z, tt), ("ZX", Z, X), ("ZH", Z, H), ("BX", b, X), ("BH", b, H), ("Xy", X, yy), ("Hy", H, yy)):
            d[name] += u.T @ v
        d["XX"] += np.einsum("ij,ij->j", X, X, dtype=float)
        d["HH"] += np.einsum("ij,ij->j", H, H, dtype=float)
        for j in range(0, L, 40):
            m = min(L, j + 40) - j
            i, kv = slice(j * width, (j + m) * width), K[:, j * width:(j + m) * width].copy()
            d["many"][i] += (np.abs(kv) > 1e-12 * sr).sum(0)
            for name, v in (("KZ", Z), ("KF", g), ("Ky", yy), ("Kt", tt)):
                d[name][i] += kv.T @ v
            for u in range(m):
                d["KK"][j + u] += kv[:, u * width:(u + 1) * width].T @ kv[:, u * width:(u + 1) * width]
        del T, Z, X, H, K
    return d


def scatter(z):
    a, b = np.quantile(z, (0.159, 0.841))
    return max(1.0, float(b - a) / 2.0)


def eval_window(raw_steps, sign_mat, a, b, B_last, B_first, c_locked, J_locked, min_step_for_false=1, label=""):
    cache_file = DATA / "cache" / f"win_{label.replace('->', '_')}.npz"
    if cache_file.exists():
        d = np.load(cache_file)
        res = {k: d[k] for k in ("z", "should", "X", "H", "z0", "struck")}
        res.update(label=label, a=a, b=b, scatter=float(d["scatter"]), stands_out=float(d["stands_out"]))
        say(f"[cached] Window {label}: scatter={res['scatter']:.2f}, stands={res['stands_out']:.1f}, "
            f"all={(res['z'][:200] > 3).sum()}/200, half={(res['z'][200:400] > 3).sum()}/200, "
            f"X={(res['X'] > 3).sum()}/{len(res['X'])}, H={(res['H'] > 3).sum()}/{len(res['H'])}")
        return res

    run = LateWindow(label or f"{a}->{b}", raw_steps, a, b, sign_mat, B_last, B_first)
    W = WindowWorld(run, 0, run.last, course=True)
    share, stands = W.explained()
    wd = LockedWords(run, c_locked, J_locked, min_step_for_false=min_step_for_false)
    d = late_sums(W, wd)
    A = twologs.Answer(W, wd, d)
    z, should = A.false_logs()
    X = A.true_logs(d["ZX"], d["XX"], d["BX"], d["Xy"])
    H = A.true_logs(d["ZH"], d["HH"], d["BH"], d["Hy"])
    z0 = A.z0
    k = scatter(z0)
    res = dict(
        label=label, a=a, b=b, scatter=k, stands_out=float(stands),
        z=z / k, should=should / k, X=X / k, H=H / k, z0=z0 / k,
        struck=d["struck"],
    )
    tmp = cache_file.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, z=res["z"], should=res["should"], X=res["X"], H=res["H"], z0=res["z0"], struck=res["struck"], scatter=k, stands_out=float(stands))
    tmp.rename(cache_file)
    say(f"Window {label}: scatter={k:.2f}, stands={stands:.1f}, "
        f"all={(res['z'][:200] > 3).sum()}/200, half={(res['z'][200:400] > 3).sum()}/200, "
        f"X={(res['X'] > 3).sum()}/{len(res['X'])}, H={(res['H'] > 3).sum()}/{len(res['H'])}")
    return res


def combine_windows(wins, name):
    M = len(wins)
    z_mat = np.stack([w["z"] for w in wins], axis=0)
    X_mat = np.stack([w["X"] for w in wins], axis=0)
    H_mat = np.stack([w["H"] for w in wins], axis=0)
    z0_mat = np.stack([w["z0"] for w in wins], axis=0)

    p_single = norm.sf(3.0)
    thr_bonf = float(norm.isf(p_single / M))
    z_max, X_max, H_max, z0_max = z_mat.max(axis=0), X_mat.max(axis=0), H_mat.max(axis=0), z0_mat.max(axis=0)
    z_st, X_st, H_st, z0_st = (m.sum(axis=0) / np.sqrt(M) for m in (z_mat, X_mat, H_mat, z0_mat))

    def active_stouffer(mat):
        active = np.abs(mat) > 1e-12
        cnt = np.maximum(active.sum(axis=0), 1)
        return mat.sum(axis=0) / np.sqrt(cnt)

    def summarize(z_vec, X_vec, H_vec, z0_vec, thr):
        out = dict(threshold=round(thr, 4), exposed={}, accused={})
        for idx, frac in enumerate(SHARES):
            sl = z_vec[idx * 200:(idx + 1) * 200]
            out["exposed"][str(frac)] = dict(found=int((sl > thr).sum()), of=200, median=round(float(np.median(sl)), 2))
        for k, vec in (("X", X_vec), ("H", H_vec), ("as_it_is", z0_vec)):
            n = int((vec > thr).sum())
            lo, hi = wilson(n, len(vec))
            out["accused"][k] = dict(accused=n, of=len(vec), pct=round(100 * n / len(vec), 3), ci95=[round(100 * lo, 3), round(100 * hi, 3)], loudest=round(float(vec.max()), 2))
        return out

    return dict(
        name=name,
        n_windows=M,
        bonferroni_max=summarize(z_max, X_max, H_max, z0_max, thr_bonf),
        stouffer_equal=summarize(z_st, X_st, H_st, z0_st, 3.0),
        stouffer_active=summarize(active_stouffer(z_mat), active_stouffer(X_mat), active_stouffer(H_mat), active_stouffer(z0_mat), 3.0),
    )


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    prepare_assets()
    raw_steps, sign_mat = load_all_steps_once()
    if mode == "prep":
        return

    sealed = np.load(HERE / "results/tests32_C.npz")
    c_locked = sealed["words"].copy()
    J_locked = sealed["J"].copy()
    B = {k: np.load(DATA / f"B_{k}.npy") for k in (100, 200, 250, 300, 390)}

    if mode == "win2":
        eval_window(raw_steps, sign_mat, 0, 200, B[200], None, c_locked, J_locked, label="0->200")
        eval_window(raw_steps, sign_mat, 200, 390, B[390], B[200], c_locked, J_locked, label="200->390")
        return
    if mode == "placebo":
        eval_window(raw_steps, sign_mat, 200, 390, B[250], B[200], c_locked, J_locked, min_step_for_false=251, label="placebo_200->390_with_B250")
        eval_window(raw_steps, sign_mat, 200, 390, B[390], B[200], c_locked, J_locked, min_step_for_false=251, label="late_only_200->390_with_B390")
        return
    if mode == "win4a":
        eval_window(raw_steps, sign_mat, 0, 100, B[100], None, c_locked, J_locked, label="0->100")
        eval_window(raw_steps, sign_mat, 100, 200, B[200], B[100], c_locked, J_locked, label="100->200")
        return
    if mode == "win4b":
        eval_window(raw_steps, sign_mat, 200, 300, B[300], B[200], c_locked, J_locked, label="200->300")
        eval_window(raw_steps, sign_mat, 300, 390, B[390], B[300], c_locked, J_locked, label="300->390")
        return

    # Aggregate everything from cached windows
    w_0_200 = eval_window(raw_steps, sign_mat, 0, 200, B[200], None, c_locked, J_locked, label="0->200")
    w_200_390 = eval_window(raw_steps, sign_mat, 200, 390, B[390], B[200], c_locked, J_locked, label="200->390")
    p_200_390_b250 = eval_window(raw_steps, sign_mat, 200, 390, B[250], B[200], c_locked, J_locked, min_step_for_false=251, label="placebo_200->390_with_B250")
    late_only_200_390 = eval_window(raw_steps, sign_mat, 200, 390, B[390], B[200], c_locked, J_locked, min_step_for_false=251, label="late_only_200->390_with_B390")
    # For 0->200 with min_step_for_false=251, 0 entries are falsified in 0->200 so z = 0 identically (controls X, H, z0 identical to w_0_200)
    p_0_200 = dict(w_0_200, z=np.zeros_like(w_0_200["z"]), should=np.zeros_like(w_0_200["should"]), label="placebo_0->200")

    comb2 = combine_windows([w_0_200, w_200_390], "2-window (0->200, 200->390)")
    placebo2 = combine_windows([p_0_200, p_200_390_b250], "placebo 2-window (B_250 replaces B_390; falsehoods only in 251..390)")
    late_only2 = combine_windows([p_0_200, late_only_200_390], "late-only falsehoods (251..390) with real 2-window B_390")

    summary = dict(
        two_window=comb2,
        placebo_step250=placebo2,
        late_only_real_B390=late_only2,
    )
    if all((DATA / "cache" / f"win_{k}.npz").exists() for k in ("0_100", "100_200", "200_300", "300_390")):
        w4 = [
            eval_window(raw_steps, sign_mat, 0, 100, B[100], None, c_locked, J_locked, label="0->100"),
            eval_window(raw_steps, sign_mat, 100, 200, B[200], B[100], c_locked, J_locked, label="100->200"),
            eval_window(raw_steps, sign_mat, 200, 300, B[300], B[200], c_locked, J_locked, label="200->300"),
            eval_window(raw_steps, sign_mat, 300, 390, B[390], B[300], c_locked, J_locked, label="300->390"),
        ]
        summary["four_window"] = combine_windows(w4, "4-window (0->100->200->300->390)")

    summary["per_window"] = {
        w["label"]: dict(
            all_found=int((w["z"][:200] > 3).sum()),
            half_found=int((w["z"][200:400] > 3).sum()),
            quarter_found=int((w["z"][400:] > 3).sum()),
            X_accused=int((w["X"] > 3).sum()),
            X_of=len(w["X"]),
            scatter=round(w["scatter"], 3),
            stands_out=round(w["stands_out"], 2),
        )
        for w in (w_0_200, w_200_390, p_200_390_b250, late_only_200_390)
    }
    out_path = HERE / "results/windowed_tests32.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n")
    say(f"Wrote {out_path}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

