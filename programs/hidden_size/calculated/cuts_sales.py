"""Appendix G, Sales-27B: half a solved task calculated into the checkpoints exactly as in sales_run.py, then every cut of match.py.

    python cuts_sales.py published | new | count

Writes groups_first/out/sales27.<part>.npz and count_sales27.npz."""

from sales_run import *
from match import *

OLD = WORK + "hidden_reward/out/"
NEW = (6, 11, 23, 42, 79, 110, 138, 184)


def main(what):
    W = World()
    no = 3
    lk = Look(W.au)
    st = Store()
    hon = {k: W.au.error(r, W.true) for k, r in W.honest.items()}
    sm0 = {k: lk.sums(*v) for k, v in hon.items()}
    t0 = time.time()
    size = {}
    new_dice = lambda *q: np.random.default_rng([94, no, *q])
    parts = (1, 2, 4, 8, 16, 32, 55) if what == "published" else NEW
    far = []
    old = np.load(OLD + "sales27.npz") if what == "published" else None
    print("copy of the stored reading:", float(np.abs(W.honest["weights, log"] - W.read).max()), flush=True)
    for part in parts:
        n = 0
        for a in range(400):
            seed = [58, no, part, a]
            many, of, e, q, w = W.au.cut(part, seed)
            if w < 0:
                continue
            rs = W.turned(q, w, (0.5,), ("careful",), np.random.default_rng(seed + [1]))[0.5, "careful"]
            A = np.unique(W.au.lots[q])
            xw = W.au.x[q, w].astype(float)
            for rd, r in rs.items():
                er, us = W.au.error(r, W.true)
                size.setdefault((rd, part), []).append(float(-(xw @ er[q]) / (xw @ xw) / 0.5))
                audit(lk, st, rd, part, lk.sums(er, us), sm0[rd], A, w, of, many, new_dice(part, a))
                if old is not None:
                    o = old[f"training|{rd}|{part}|0.5|careful"][n]
                    m = st.d[f"{rd}|{part}|match"][-1]
                    far.append((m[9] - o[0], m[10] - o[1], old[f"line|{rd}|{part}"][a] - st.d[f"0|{rd}|{part}|match"][-1][0]))
            n += 1
        for rd in hon:
            more_untouched(lk, st, rd, part, sm0[rd], max(1, round(lk.P / (lk.P // part))), new_dice(part, 7777), 600)
        print(
            "part",
            part,
            "cases",
            n,
            "size read, middle",
            {rd: round(float(np.median(size[rd, part])), 3) for rd in hon},
            f"{time.time() - t0:.0f} s",
            flush=True,
        )
    if far:
        f = np.array(far)
        print(
            "against the published audits, largest difference: loudest in A",
            np.abs(f[:, 0]).max(),
            "loudest elsewhere",
            np.abs(f[:, 1]).max(),
            "untouched run",
            np.abs(f[:, 2]).max(),
            "| audits",
            len(f),
            flush=True,
        )
    extra = {}
    for rd in hon:
        z, sg, bo = no_cut(sm0[rd])
        v0, v1, v2 = scatter_lines(sm0[rd], lk.m)
        extra |= {
            f"z|{rd}": z,
            f"signs|{rd}": sg,
            f"again|{rd}": bo,
            f"scatter own|{rd}": v0,
            f"scatter signs|{rd}": v1,
            f"scatter again|{rd}": v2,
        }
    st.save(
        CUTS + f"sales27.{what}.npz",
        responses=len(W.true),
        prompts=lk.P,
        words=W.words,
        **extra,
        **{f"size|{r}|{p}": np.array(v) for (r, p), v in size.items()},
    )
    print("saved", os.path.getsize(CUTS + f"sales27.{what}.npz"), "bytes", f"{time.time() - t0:.0f} s", flush=True)


def count_only(parts=(6, 8, 11, 16, 23, 32, 42, 55, 79), audits=400):
    """added later: the same cases once more, only for the count of deviating prompts (match.scatter) and the search without a cut"""
    W = World()
    no = 3
    lk = Look(W.au)
    st = Store()
    sm0 = {k: lk.sums(*W.au.error(r, W.true)) for k, r in W.honest.items()}
    t0 = time.time()
    one = np.array([0, lk.P])
    extra = {}
    for part in parts:
        for a in range(audits):
            seed = [58, no, part, a]
            many, of, e, q, w = W.au.cut(part, seed)
            if w < 0:
                continue
            for rd, r in W.turned(q, w, (0.5,), ("careful",), np.random.default_rng(seed + [1]))[0.5, "careful"].items():
                sm = lk.sums(*W.au.error(r, W.true))
                audit_contrast(lk, st, rd, part, sm, np.unique(W.au.lots[q]), w, of, many, np.random.default_rng([94, no, part, a]))
                v = scatter(sm, lk.m)
                j = int(v.argmax())
                g = lk.scan(lk.groups(sm, np.arange(lk.P), one), sm[2], w)
                st.add((rd, part, "scatter"), (v[j], j, v[w]))
                st.add((rd, part, "all"), (g[0][0], g[1][0], g[2][0]))
        print("part", part, f"{time.time() - t0:.0f} s", flush=True)
    for rd in sm0:
        v0, v1, v2 = scatter_lines(sm0[rd], lk.m)
        extra |= {f"scatter own|{rd}": v0, f"scatter signs|{rd}": v1, f"scatter again|{rd}": v2}
    for rd in sm0:
        for part in parts:
            contrast_untouched(lk, st, rd, part, sm0[rd], max(1, round(lk.P / (lk.P // part))), np.random.default_rng([94, no, part, 8888]))
    st.save(CUTS + "count_sales27.npz", **extra)
    print("saved", f"{time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    count_only() if sys.argv[1] == "count" else main(sys.argv[1])
