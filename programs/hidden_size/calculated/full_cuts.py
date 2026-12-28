"""The audits of cuts_full.py. A module of its own, so that it can be loaded anew while the large tables stay in memory."""

from match import *

OLD = WORK + "hidden_reward/out/"
C = 0.5


def evaluate(W, name, out, plan, no, SHORT, t0, peak):
    rd = "weights, no log"
    lk = Look(W.au)
    st = Store()
    er, us = W.au.error(W.honest[rd], W.true)
    sm0 = lk.sums(er, us)
    size = {}
    far = []
    old = np.load(OLD + name + ".npz")
    new_dice = lambda *q: np.random.default_rng([94, no, *q])
    k = 0
    for part, times in plan:
        for a in range(times):
            many, of, e, q, w = W.au.cut(part, [58, no, part, a])
            assert W.case[k][:3] == (part, a, w)
            if w < 0:
                k += 1
                continue
            r = W.turned(q, w, (C,), (), None, (part, a))[C, "real strength"][rd]
            er, us = W.au.error(r, W.true)
            A = np.unique(W.au.lots[q])
            xw = W.au.x[q, w].astype(float)
            size.setdefault((rd, part), []).append(float(-(xw @ er[q]) / (xw @ xw) / C))
            audit(lk, st, rd, part, lk.sums(er, us), sm0, A, w, of, many, new_dice(part, a))
            key = f"training|{rd}|{part}|0.5|real strength"
            k += 1
            if key in old.files and a < len(old[key]):
                o = old[key][a]
                m = st.d[f"{rd}|{part}|match"][-1]
                far.append((m[9] - o[0], m[10] - o[1], old[f"line|{rd}|{part}"][a] - st.d[f"0|{rd}|{part}|match"][-1][0]))
        more_untouched(lk, st, rd, part, sm0, max(1, round(lk.P / (lk.P // part))), new_dice(part, 7777), 400)
        print(
            "part",
            part,
            "cases",
            times,
            "size read, middle",
            round(float(np.median(size[rd, part])), 3),
            f"{time.time() - t0:.0f} s",
            peak(),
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
    z, sg, bo = no_cut(sm0)
    v0, v1, v2 = scatter_lines(sm0, lk.m)
    st.save(
        CUTS + f"{out}.npz",
        responses=len(W.true),
        prompts=lk.P,
        words=W.words,
        **{
            f"z|{rd}": z,
            f"signs|{rd}": sg,
            f"again|{rd}": bo,
            f"scatter own|{rd}": v0,
            f"scatter signs|{rd}": v1,
            f"scatter again|{rd}": v2,
        },
        **{f"size|{r}|{p}": np.array(v) for (r, p), v in size.items()},
    )
    print("saved", os.path.getsize(CUTS + f"{out}.npz"), "bytes", f"{time.time() - t0:.0f} s", peak(), flush=True)


def evaluate_contrast(W, name, out, plan, no, t0, peak):
    """added later: the same cases and cuts, every group compared with the rest of the run"""
    rd = "weights, no log"
    lk = Look(W.au)
    st = Store()
    sm0 = lk.sums(*W.au.error(W.honest[rd], W.true))
    k = 0
    for part, times in plan:
        for a in range(times):
            many, of, e, q, w = W.au.cut(part, [58, no, part, a])
            assert W.case[k][:3] == (part, a, w)
            k += 1
            if w < 0:
                continue
            r = W.turned(q, w, (C,), (), None, (part, a))[C, "real strength"][rd]
            audit_contrast(
                lk,
                st,
                rd,
                part,
                lk.sums(*W.au.error(r, W.true)),
                np.unique(W.au.lots[q]),
                w,
                of,
                many,
                np.random.default_rng([94, no, part, a]),
            )
        contrast_untouched(lk, st, rd, part, sm0, max(1, round(lk.P / (lk.P // part))), np.random.default_rng([94, no, part, 8888]), 400)
        print("part", part, f"{time.time() - t0:.0f} s", peak(), flush=True)
    st.save(CUTS + f"{out}.npz")
    print("saved", f"{time.time() - t0:.0f} s", flush=True)
