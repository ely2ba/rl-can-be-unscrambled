"""Wrong masks with full fine-tuning: Repair-30B, first run, steps 11 to 100, nine stretches of ten steps, output matrix along one fixed
direction; and the last stretches of Repair-32B.

    python repair_equations.py full30        python repair_equations.py full32 <first step>

Model of programs/full_weights/full.py, but with known rewards: change of token w = sum over responses of (right - mean) / spread / own
length x (share of the step's gradient that has arrived) x push of w, divided by (usual size of w's gradient + floor); the unweighted
sums of all pushes are taken out as common columns. B1 doubtful = reasoning, rest = tool calls; B2 doubtful = tool output (whole
prompts); B3 doubtful = own words of earlier turns.

writes  WORK/masks/<set>_equations.npz

needs programs/full_weights (full.py, repair32/) on PYTHONPATH, and the working files that those programs write."""

import json
import os
import sys
import time
from pathlib import Path

WORK = Path(os.environ.get("WORK", "work"))


import numpy as np
from full import FLOOR, HALF, hold
from share import solve

BYPAY = (
    "first" not in sys.argv
)  # AFTERWARDS: usual size of a row's gradient from advantage x push (over length), not from the push alone; without it a handful of responses with about 100 tokens decide the result ("first" = the version that was run first). For tool output (B2) sizes and errors also count the tool output, as the log claims; without that rows that hardly moved gave it an absurd precision
H = f"{WORK}/"
HERE = f"{WORK}/masks/"
V = 151936
t0 = time.time()


def step(s):
    a = np.load(f"{H}repair30/log mean {s}.npz")
    b = np.load(f"{HERE}repair30_logs/r1_{s:03d}.npz")
    m = len(a["own"])
    share = a["right"] / 8
    pay = (a["score"] - share) / np.sqrt(np.maximum(share * (1 - share), 1e-9)) * 5000 / np.maximum(a["own"], 1)
    tool = (b["tool"].astype(np.uint32) << 16).view(np.float32)
    return dict(
        m=m,
        group=a["group"],
        pay=pay,
        own=a["own"],
        repo=b["repo"],
        ans=a["answer"],
        word=a["word"],
        push=a["push"],
        call=b["call"],
        last=b["last"],
        all0=a["all0"],
        all8=a["all8"],
        tool_at=b["tool_at"],
        tool_word=b["tool_word"],
        tool=tool,
        turns=b["turns"],
        owncall=b["owncall"],
        ownlast=b["ownlast"],
        toolwords=b["toolwords"],
    )


def gram(i, w, x, M, most=60):
    """sum over tokens of x x' for entries (column i, token w, value x), M columns"""
    G = np.zeros((M, M), np.float32)
    o = np.argsort(w, kind="stable")
    i, w, x = i[o], w[o], x[o].astype(np.float32)
    u, at, many = np.unique(w, return_index=True, return_counts=True)
    for k in range(1, most + 1):
        q = at[many == k]
        for c in range(0, len(q), max(1, 2_000_000 // k**2)):
            r = q[c : c + max(1, 2_000_000 // k**2)][:, None] + np.arange(k)
            I, X = i[r], x[r]
            np.add.at(G.ravel(), (I[:, :, None] * M + I[:, None, :]).ravel(), (X[:, :, None] * X[:, None, :]).ravel())
    q = np.flatnonzero(many > most)
    col = np.full(len(u), -1)
    col[q] = np.arange(len(q))
    c = np.repeat(col, many)
    for a in range(0, len(q), 2500):
        j = (c >= a) & (c < a + 2500)
        D = np.zeros((M, min(2500, len(q) - a)), np.float32)
        np.add.at(D, (i[j], c[j] - a), x[j])
        G += D @ D.T
    return G


class Interval:
    """products of all responses that act on the change between two saves. i, w, p: response, token, push (sum of 1 - p over its own places); first: share of the push that lies in the reasoning; last: in the last turn; h: share of the response's gradient that arrived; pay: advantage (over length, if the
    trainer averages over the response); tool = (response that stands for the prompt, token, advantage-weighted count times h); extra: more common columns; y, size: change of every output row along the direction, and its length; dim: numbers in a row"""

    def __init__(s, i, w, p, first, last, h, pay, M, tool, extra, y, size, dim, updates):
        ti, tw, tx, th = tool
        own = np.bincount(w, minlength=V) > 0
        s.M = M
        s.tables = {}
        size_ = lambda who, x: np.bincount(who, x**2, V)
        known = pay[i] if BYPAY else 1.0
        for kind in ("B1", "B3", "B2"):
            if kind != "B3":  # weights of the tokens. B2: sizes and errors with the tool output counted, as the log claims
                usual = np.sqrt((size_(w, p * known) + (size_(tw, tx) if kind == "B2" else 0)) / updates)
                used = own & (size > 0)
                damp = np.where(own, 1 / (usual / np.median(usual[own]) + FLOOR), 0)
                s2 = (size_(w, p * h[i] * known) + (size_(tw, tx * th) if kind == "B2" else 0)) * damp**2
                rounding = np.maximum(size, 1e-12) / dim**0.5
                big = used & (s2 > np.median(s2[used]))
                unit = HALF * np.sqrt(np.median(np.maximum(y**2 - rounding**2, 0)[big]) / np.median(s2[big]))
                allpush = np.bincount(w, p * h[i], V) * damp
                err = np.sqrt(rounding**2 + unit**2 * (s2 + allpush**2 / M))
                W = np.where(used, damp * unit / err, 0)
                t = np.where(used, y / err, 0)
                com = (
                    np.stack(
                        [
                            np.bincount(w, p * h[i] * first, V),
                            np.bincount(w, p * h[i] * (1 - first), V),
                            *extra,
                            1 / np.maximum(damp, 1e-9),
                        ],
                        1,
                    )
                    * W[:, None]
                )
                com = com[:, np.linalg.norm(com, axis=0) > 0]
                com = com / np.linalg.norm(com, axis=0)
                Q = np.linalg.qr(com)[0]
                t = t - Q @ (Q.T @ t)
                x = p * h[i] * pay[i] * W[w]
            a_, b_ = {
                "B1": ((i, w, x * first), (i, w, x * (1 - first))),
                "B3": ((i, w, x * (1 - last)), (i, w, x * last)),
                "B2": ((ti, tw, tx * th * W[tw]), (i, w, x)),
            }[kind]
            I, U, X = np.concatenate([a_[0], b_[0] + M]), np.concatenate([a_[1], b_[1]]), np.concatenate([a_[2], b_[2]])
            q = X != 0
            G = gram(I[q], U[q], X[q], 2 * M)
            P = np.stack([np.bincount(I, X * Q[U, k], 2 * M) for k in range(Q.shape[1])], 1).astype(np.float32)
            G -= P @ P.T
            r = np.bincount(I, X * t[U], 2 * M)
            aa, ab, bb = G[:M, :M], G[:M, M:], G[M:, M:]
            ra, rb = r[:M], r[M:]
            if kind == "B2":
                oo, ao1, bo1, oo1, ro = float(bb.sum()), ab.sum(1), bb.sum(1), bb.sum(1), rb
            else:
                oo, ao1, bo1, ro = float(G.sum()), aa.sum(1) + ab.sum(1), ab.sum(0) + bb.sum(1), ra + rb
                oo1 = ao1 + bo1
            f, k_ = 1 / oo, 1 / np.sqrt(oo) / np.linalg.norm(t)
            s.tables[kind] = dict(
                aa=aa * f, ab=ab * f, bb=bb * f, ao1=ao1 * f, bo1=bo1 * f, oo1=oo1 * f, oo=1.0, ra=ra * k_, rb=rb * k_, ro=ro * k_
            )

    def normal(s, kind, sets, place):
        """sets: index arrays of responses (whole run); place: whole run -> row here or -1. -> [9, sets]"""
        t = s.tables[kind]
        out = np.zeros((9, len(sets)))
        for d, F in enumerate(sets):
            j = place[F]
            j = j[j >= 0]
            if len(j):
                r = np.ix_(j, j)
                aa, ab, bb = t["aa"][r].sum(), t["ab"][r].sum(), t["bb"][r].sum()
                ra, rb, ro = t["ra"][j].sum(), t["rb"][j].sum(), t["ro"][j].sum()
                ao, bo, oo1 = t["ao1"][j].sum(), t["bo1"][j].sum(), t["oo1"][j].sum()
            else:
                aa = ab = bb = ra = rb = ro = ao = bo = oo1 = 0.0
            if kind == "B2":
                aw, bw, ww = ao - ab, bo - bb, 1 - 2 * oo1 + bb
            else:
                aw, bw, ww = ao - aa - ab, bo - ab - bb, 1 - 2 * oo1 + aa + 2 * ab + bb
            out[:, d] = aa, ab, aw, bb, bw, ww, ra, rb, t["ro"].sum() - ro
        return out


def interval30(a, logs, first):
    """steps a - 3 .. a + 10 beside the change from save a to save a + 10"""
    S = [t for t in range(max(7, a - 3), a + 11) if t in logs]
    held = np.array([hold(t, a, a + 10) for t in S])
    at = np.r_[0, np.cumsum([logs[t]["m"] for t in S])]
    M = at[-1]
    c = lambda k: np.concatenate([logs[t][k] for t in S])
    i = np.concatenate([logs[t]["ans"].astype(np.int64) + at[j] for j, t in enumerate(S)])
    z = np.load(f"{H}repair30/change mean {a + 10}.npz")
    ti, tw, tx, th = [], [], [], []
    for j, t in enumerate(S):
        L = logs[t]
        u, one = np.unique(L["group"], return_index=True)
        for k, o in zip(u, one):
            r = slice(L["tool_at"][k], L["tool_at"][k + 1])
            n = r.stop - r.start
            ti.append(np.full(n, at[j] + o))
            tw.append(L["tool_word"][r])
            tx.append(L["tool"][r].astype(float))
            th.append(np.full(n, held[j]))
    I = Interval(
        i,
        c("word").astype(np.int64),
        c("push").astype(float),
        1 - c("call") / 255,
        c("last") / 255,
        np.repeat(held, np.diff(at)),
        c("pay"),
        M,
        tuple(np.concatenate(q) for q in (ti, tw, tx, th)),
        [sum(hh * logs[t][k] for hh, t in zip(held, S)) for k in ("all0", "all8")],
        z["y"].astype(float),
        z["size"].astype(float),
        2048,
        len(S),
    )
    I.index = np.concatenate([first[t] + np.arange(logs[t]["m"]) for t in S])
    return I


def step32(s, z=None, cache={}):
    """the same fields for a step of the 32B run, from p/r32.npz"""
    if not cache:
        q = np.load(HERE + "r32.npz")
        cache |= {k: q[k] for k in q.files}
        cache["at"] = np.r_[0, np.cumsum(cache["n"])]
        cache["upd"] = np.load(H + "repair32/sched.npz")["upd"]
    c = cache
    j = np.flatnonzero(c["step"] == s)
    if not len(j):
        raise FileNotFoundError
    j = j[np.argsort(c["num"][j])]
    e = np.concatenate([np.arange(c["at"][k], c["at"][k + 1]) for k in j])
    u, group = np.unique(c["num"][j] // 8, return_inverse=True)
    tools = [np.flatnonzero(c["tool_task"] == t) for t in u]
    return dict(
        m=len(j),
        group=group,
        pay=c["adv"][j],
        own=c["own"][j],
        repo=c["repo"][j],
        ans=np.repeat(np.arange(len(j)), c["n"][j]),
        word=c["word"][e],
        push=c["push"][e],
        call=255 - c["think"][e],
        last=c["last"][e],
        upd=c["upd"][c["num"][j]],
        tool_at=np.r_[0, np.cumsum([len(q) for q in tools])],
        tool_word=np.concatenate([c["tool_word"][q] for q in tools]),
        tool=np.concatenate([c["tool"][q] for q in tools]).astype(float),
        turns=c["turns"][j],
        owncall=(c["own"] - c["ownthink"])[j],
        ownlast=c["ownlast"][j],
        toolwords=c["toolwords"][j],
    )


def interval32(a, logs, first):
    """steps a - 2 .. a + 9 beside the change from save a - 1 to save a + 9; 8 updates a step"""
    save = a + 9
    A, E = 8 * (save - 9), 8 * save + 7
    S = [t for t in range(a - 2, a + 10) if t in logs]
    at = np.r_[0, np.cumsum([logs[t]["m"] for t in S])]
    M = at[-1]
    c = lambda k: np.concatenate([logs[t][k] for t in S])
    i = np.concatenate([logs[t]["ans"] + at[j] for j, t in enumerate(S)])
    U = c("upd")
    s = np.maximum(U, A)
    h = np.where(U <= E, 0.9 ** (s - U) - 0.9 ** (E - U + 1), 0.0)
    z = np.load(f"{H}repair32/head_{save}.npz")
    axis = np.load(H + "repair32/axis_by_stretch.npy")[(save - 9) // 10]
    ti, tw, tx, th = [], [], [], []
    for j, t in enumerate(S):
        L = logs[t]
        u, one = np.unique(L["group"], return_index=True)
        for k, o in zip(u, one):
            r = slice(L["tool_at"][k], L["tool_at"][k + 1])
            n = r.stop - r.start
            ti.append(np.full(n, at[j] + o))
            tw.append(L["tool_word"][r])
            tx.append(L["tool"][r].astype(float))
            th.append(np.full(n, h[at[j] + np.flatnonzero(L["group"] == k)].mean()))
    y = z["y"].astype(float) @ axis
    I = Interval(
        i,
        c("word").astype(np.int64),
        c("push").astype(float),
        1 - c("call") / 255,
        c("last") / 255,
        h,
        c("pay"),
        M,
        tuple(np.concatenate(q) for q in (ti, tw, tx, th)),
        [],
        y - np.median(y),
        z["size"].astype(float),
        5120,
        8 * len(S),
    )
    I.index = np.concatenate([first[t] + np.arange(logs[t]["m"]) for t in S])
    return I


def main(first_step=11, last_step=100, name="full30", D=400):
    dice = np.random.default_rng(58)
    logs = {}
    for s in range(first_step - 4, last_step + 1):
        try:
            logs[s] = (step if name == "full30" else step32)(s)
        except FileNotFoundError:
            print("step", s, "is missing", flush=True)
    S = [s for s in logs if s >= first_step]
    first, n = {}, 0
    for s in S + [s for s in logs if s < first_step]:
        first[s] = n
        n += logs[s]["m"]
    N = sum(logs[s]["m"] for s in S)
    total = n
    prompt = np.concatenate([s * 1000 + logs[s]["group"] for s in S])
    prompt = np.unique(prompt, return_inverse=True)[1]
    repo = np.concatenate([logs[s]["repo"] for s in S]).astype(int)
    np_ = prompt.max() + 1
    prepo = np.zeros(np_, int)
    prepo[prompt] = repo
    psize = np.bincount(prompt)
    of = np.split(np.argsort(prompt, kind="stable"), np.cumsum(psize)[:-1])
    names = sorted(set(json.load(open(HERE + "repos.json")).values()))
    assert name == "full30" or list(names) == list(np.load(HERE + "r32.npz")["names"])
    q = lambda k: np.concatenate([logs[s][k] for s in S])
    print(
        name,
        "trained responses",
        N,
        "prompts",
        np_,
        "| own tokens a response, middle",
        np.median(q("own")),
        "| in calls",
        round(q("owncall").sum() / q("own").sum(), 3),
        "| in the last turn",
        round(q("ownlast").sum() / q("own").sum(), 3),
        "| tool tokens per own token",
        round(q("toolwords").sum() / q("own").sum(), 2),
        "| turns",
        np.median(q("turns")),
        flush=True,
    )

    def sets(way, n, D, pool=None):
        pool = np.arange(np_) if pool is None else pool
        if way == "spread":
            mine = np.flatnonzero(np.isin(prompt, pool))
            return [dice.choice(mine, n, replace=False) for _ in range(D)] if n <= len(mine) else []
        can = [pool[prepo[pool] == k] for k in range(len(names))]
        can = [c for c in can if psize[c].sum() >= n]
        w = np.array([len(c) for c in can], float)
        out = []
        if (way == "real" and not can) or psize[pool].sum() < n:
            return []
        for _ in range(D):
            p = dice.permutation(pool) if way == "random" else dice.permutation(can[dice.choice(len(can), p=w / w.sum())])
            c = np.cumsum(psize[p])
            k = max(1, int(np.argmin(np.abs(c - n))) + 1)
            out.append(np.concatenate([of[j] for j in p[:k]]))
        return out

    plan, keys = [], []

    def add(key, some):
        keys.extend([key] * len(some))
        plan.extend(some)

    add(("all",), [np.arange(N)])
    shares = (0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2)
    pools = [np.unique(dice.integers(np_, size=np_)) for _ in range(12)]
    for x in shares:
        for way in ("spread", "random", "real"):
            add(("curve", x, way), sets(way, max(1, round(x * N)), D if x < 0.1 else D // 4))
            if x <= 0.02:
                for j, p in enumerate(pools):
                    add(("pool", x, way, j), sets(way, max(1, round(x * N)), 60, p))
    for n in (16, 32, 64, 128, 256, 512):
        for way in ("random", "real"):
            add(("size", n, way), sets(way, n, D))
    add(("env",), [np.flatnonzero(repo == k) for k in range(len(names))])
    for r in range(100):
        p = prepo[dice.permutation(np_)]
        add(("null", r), [np.flatnonzero(p[prompt] == k) for k in range(len(names))])
    for x, R in ((0.01, 60), (0.02, 100), (0.05, 100), (0.1, 100)):
        m = round(1 / x)
        for r in range(R):
            p = (dice.permutation(np_) % m)[prompt]
            o = np.argsort(p, kind="stable")
            add(("audit", x, r), np.split(o, np.cumsum(np.bincount(p, minlength=m))[:-1]))
    print("sets", len(plan), f"{time.time() - t0:.0f} s", flush=True)
    E = {k: [] for k in ("B1", "B2", "B3")}
    for a in range(first_step - 1, last_step, 10) if name == "full30" else range(first_step, last_step, 10):
        I = (interval30 if name == "full30" else interval32)(a, logs, first)
        place = np.full(total, -1)
        place[I.index] = np.arange(I.M)
        t1 = time.time()
        for kind in E:
            E[kind].append(I.normal(kind, plan, place))
        e = {k: v[-1][:, 0] for k, v in E.items()}
        whole = {k: np.linalg.solve([[v[0], v[1]], [v[1], v[3]]], [v[6], v[7]]) for k, v in e.items()}
        print(
            f"steps {a + (name == 'full30')} to {a + 9 + (name == 'full30')}: {I.M} responses in the equations; share of the first part over the second: "
            + ", ".join(f"{k} {c[0] / c[1]:+.4f}" for k, c in whole.items()),
            "| explained",
            {k: round(float(c @ v[6:8]) ** 0.5, 3) for (k, c), v in zip(whole.items(), e.values())},
            f"{t1 - t0:.0f} s, sets {time.time() - t1:.0f} s",
            flush=True,
        )
        del I
    return dict(
        E={k: np.array(v) for k, v in E.items()},
        keys=keys,
        size=np.array([len(p) for p in plan]),
        N=N,
        np_=int(np_),
        names=names,
        repo=repo,
        prompt=prompt,
    )


if __name__ == "__main__":
    import resource

    name = sys.argv[1] if len(sys.argv) > 1 else "full30"
    r = main() if name == "full30" else main(int(sys.argv[2]), 179, "full32")
    np.savez_compressed(
        f"{HERE}{name}_equations.npz",
        **{f"E_{k}": v.astype(np.float32) for k, v in r["E"].items()},
        keys=np.array([json.dumps(k) for k in r["keys"]]),
        size=r["size"],
        N=r["N"],
        np_=r["np_"],
        names=np.array(r["names"]),
        repo=r["repo"],
        prompt=r["prompt"],
    )
    print("saved", f"{time.time() - t0:.0f} s, {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024} MB")
