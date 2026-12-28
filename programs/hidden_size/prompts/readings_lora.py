"""Appendix J, the runs with LoRA and a checkpoint after every step: reading, logged reward, words and group of every response; and what
the reader would return if the correct log were all there is. The readers' own equations, without any weights.

    python readings_lora.py sales       -> real_groups/g3.npz     Sales-27B
    python readings_lora.py apollo      -> real_groups/g4a.npz    Coding-32B, two more runs
    python readings_lora.py five        -> real_groups/g4b.npz    Coding-32B, all five runs, a second reading made with other settings

Arrays: read, true (logged reward), lots (prompt), X (words that 20% to 80% of the responses hold), words, long, step, run, m (expected
reading, on the scale of the reading), label (scenario, or type of problem), label2 (letter of the problem in its contest)."""

from common import *
import re


def gain(v, ridge=0.1, short=0.1):
    """split() of read.py sends the change  sum t_j v_j z'  to  Q (V' ...): the matrix that turns true pays into read ones"""
    size = np.linalg.norm(v, axis=1, keepdims=True)
    w = v / np.maximum(size, 1e-9)
    g = w @ w.T
    return (
        np.linalg.solve(g + ridge * np.eye(len(w), dtype=w.dtype), g)
        * (size / np.maximum(size**2 + short * (size**2).mean(), 1e-18))
        * size.T
    )


def table(has, n):
    who, word = np.repeat(np.arange(n), [len(h) for h in has]), np.concatenate(has)
    share = np.bincount(word) / n
    words = np.flatnonzero((share > 0.2) & (share < 0.8))
    col = np.full(len(share), -1)
    col[words] = np.arange(len(words))
    X = np.zeros((n, len(words)), np.uint8)
    c = col[word]
    X[who[c >= 0], c[c >= 0]] = 1
    return X, words


def finish(name, read, true, lots, has, long, step, run, Q, labels):
    """Q: list of (rows, matrix). m: true pay through Q, minus the prompt's mean, every step brought to the spread of its claim as the reading was"""
    m = np.zeros(len(read))
    sc = np.zeros(len(read))
    t = centre(true.astype(float), lots)
    for rows, q in Q:
        a = q @ true[rows]
        l = np.unique(lots[rows], return_inverse=True)[1]
        a = centre(a, l)
        k = t[rows].std() / max(a.std(), 1e-12)
        m[rows] = a * k
        sc[rows] = k
    X, words = table(has, len(read))
    first = np.unique(lots, return_index=True)[1]
    np.savez_compressed(
        E + name + ".npz",
        read=read,
        true=true,
        lots=lots,
        X=X,
        words=words,
        long=long,
        step=step,
        run=run,
        m=m,
        scale=sc,
        label=labels[0][first],
        label2=labels[1][first],
    )
    off = np.r_[0, np.cumsum([len(r) for r, _ in Q])]
    np.savez_compressed(
        E + name + "_ops.npz",
        rows=np.concatenate([r for r, _ in Q]),
        off=off,
        q=np.concatenate([q.astype(np.float16).ravel() for _, q in Q]),
    )
    r = centre(read.astype(float), lots)
    print(
        name,
        len(read),
        "responses",
        lots.max() + 1,
        "prompt groups",
        X.shape[1],
        "tokens | labels",
        len(np.unique(labels[0])),
        len(np.unique(labels[1])),
        "steps",
        len(Q),
    )


def types(pid, lots):
    """main type: the rarest of the problem's tags among the tags that at least 5 % of the prompt groups have, else 'other'; second label: letter of the task in its contest"""
    cc = json.load(open(E + "labels_cc.json"))
    first = np.unique(lots, return_index=True)[1]
    cnt = collections.Counter(t for p in pid[first] for t in set(cc[p][3] or []))
    ok = {t: c for t, c in cnt.items() if c >= 0.05 * len(first) and t}
    main = {p: min((t for t in (cc[p][3] or []) if t in ok), key=lambda t: (ok[t], t), default="other") for p in np.unique(pid)}
    let = {p: (re.match(r"^\d+_([A-Z])", p) or [None, "none"])[1] for p in np.unique(pid)}
    print("tags with at least 5 %:", ok)
    a, b = np.array([main[p] for p in pid]), np.array([let[p] for p in pid])
    b = np.where(b >= "I", "I and later", b)
    b = np.where(np.isin(pid, [p for p in let if let[p] == "none"]), "none", b)
    print(
        "prompt groups by main type",
        collections.Counter(a[first].tolist()).most_common(),
        "| by letter",
        sorted(collections.Counter(b[first].tolist()).items()),
    )
    return a, b


if __name__ == "__main__":
    t0 = time.time()
    what = sys.argv[1]
    if what == "sales":
        from sales_log import sales

        F = SALES
        read, true, has, where, long, _ = sales(F)
        T = np.load(SALES + "tasks.npz")
        d = np.load(F + "sales.npz")
        W = np.load(F + "words.npy")
        Q = []
        scen = np.full(len(read), "", "<U20")
        for run in np.unique(d["run"]):
            z = {k: v for k, v in np.load(F + f"log {run}.npz").items()}
            own = z["kind"] < 2
            ep, wo, we = z["episode"][own], z["word"][own], z["weight"][own]
            now = np.zeros(len(W), np.float32)
            for k in range(20):
                a, b = np.searchsorted(ep, (k * 128, (k + 1) * 128))
                seen, at = np.unique(wo[a:b], return_inverse=True)
                v = np.zeros((128, len(seen)), np.float32)
                np.add.at(v, (ep[a:b] - k * 128, at), we[a:b])
                v = v - v.sum(1, keepdims=True) * (np.bincount(at) / len(at)).astype(np.float32)
                p = np.searchsorted(W, seen)
                now = 0.95 * now
                now[p] += 0.05 * (v**2).sum(0)
                r = np.flatnonzero((d["run"] == run) & (d["step"] == k))
                if not len(r):
                    continue
                paid = np.flatnonzero(z["paid"][k * 128 : (k + 1) * 128])
                assert len(paid) == len(r) and (z["problem"][k * 128 + paid] == d["group"][r]).all()
                g = gain(v / np.sqrt(now[p]))
                Q.append((r, g[np.ix_(paid, paid)]))
                scen[r] = T[run + " task"][k * 128 + paid]  # episodes that were not trained had pay 0
        lots = np.unique(where, axis=0, return_inverse=True)[1].ravel()
        finish("g3", read, true, lots, has, long, d["step"].astype(int), d["run"], Q, (scen, d["group"].astype(str)))
    if what == "apollo":
        from coding_log import Coding, coding

        d = dict(np.load(READINGS + "coding_two.npz"))
        read, true, has, where, long, _ = coding(d)
        A = Coding()
        A.listen("run-3", range(61, 157))
        print("listened", round(time.time() - t0), "s", flush=True)
        Q = []
        pid = np.full(len(read), "", "<U80")
        tab = {r: np.load(CODING + f"tables/table_{r}.npz")["pid"] for r in ("run-3", "run-4")}
        ts = {r: np.load(CODING + f"tables/table_{r}.npz")["steps"] for r in tab}
        for run in np.unique(d["run"]):
            for s in np.unique(d["step"][d["run"] == run]):
                r = np.flatnonzero((d["run"] == run) & (d["step"] == s))
                v, a = A.side(run, s)
                v = A.quiet(v.T).T
                paid = np.flatnonzero(a["paid"])
                assert (paid == d["answer"][r]).all()
                g = gain(v)
                Q.append((r, g[np.ix_(paid, paid)]))
                pid[r] = tab[run][np.flatnonzero(ts[run] == s)[0]][d["problem"][r]]
        lots = np.unique(where, axis=0, return_inverse=True)[1].ravel()
        finish("g4a", read / 4, true / 4, lots, has, long, d["step"].astype(int), d["run"], Q, types(pid, lots))
    if what == "five":
        Z = np.load(READINGS + "coding_five.npz")
        D = {k: [] for k in ("read", "true", "lot", "long", "step", "run", "pid")}
        has, Q, n = [], [], 0
        for ri, run in enumerate(("parent", "run-1", "run-2", "run-3", "run-4")):
            st, adv, grp, ntr, nall, Y, live, est = (
                Z[f"{run}|{k}"] for k in ("steps", "adv", "grp", "ntr", "nall", "Y", "live", "others|s")
            )
            s2 = np.load(CODING + f"sums/{run}.npz")
            VV, ng, s2s = s2["VVg"], s2["ng"], s2["steps"].tolist()
            T = np.load(CODING + f"tables/table_{run}.npz")
            ts = T["steps"].tolist()
            e = np.r_[np.searchsorted(T["s"], T["steps"]), len(T["s"])]
            for i, s in enumerate(st):
                paid = np.flatnonzero(ntr[i] > 0)
                if not live[i]:
                    continue
                j = s2s.index(s)
                G = VV[j].astype(float)
                nn = ng[j].astype(float)
                q = np.linalg.solve(G + 0.3 * np.eye(64), G) * nn[None] / nn[:, None] * ((np.maximum(nall[i], 30) / 700.0) ** 0.2)[:, None]
                rows = np.arange(n, n + len(paid))
                Q.append((rows, q[np.ix_(paid, paid)]))
                n += len(paid)
                y = Y[i][paid]
                x = est[i][paid]
                x = x / x.std() * y.std()
                k = ts.index(s)
                a, w, c = (T[f][e[k] : e[k + 1]] for f in ("a", "w", "n"))
                has += [np.unique(w[(a == b) & (c > 0)]) for b in paid]
                [
                    D[f].extend(v)
                    for f, v in (
                        ("read", x),
                        ("true", adv[i][paid]),
                        ("lot", ri * 10**6 + s * 10 + grp[i][paid]),
                        ("long", nall[i][paid]),
                        ("step", [s] * len(paid)),
                        ("run", [run] * len(paid)),
                        ("pid", T["pid"][k][grp[i][paid]]),
                    )
                ]
        D = {k: np.array(v) for k, v in D.items()}
        lots = np.unique(D["lot"], return_inverse=True)[1]
        finish("g4b", D["read"] / 4, D["true"] / 4, lots, has, D["long"], D["step"], D["run"], Q, types(D["pid"], lots))
    print(round(time.time() - t0), "s")
